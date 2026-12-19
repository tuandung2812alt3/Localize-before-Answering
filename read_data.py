""" data loader for Heal-MedVQA (VinDr-CXR & MIMIC-CXR) in HF parquet format.

Provides:
  - load_split / load_by_source: read VinDr and/or MIMIC rows by source from HF parquet splits.
  - parse_hf_id / get_patient_id / resolve_image_path: map HF image_id to patient, study, dicom & file path.
  - decode_mask: decode COCO-RLE mask encoding to a normal (H, W) uint8 binary mask in {0, 1}.
  - HealMedVQADataset: lightweight torch.utils.data.Dataset compatible with train_ds.py's collate_fn.
"""
import glob
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

DEFAULT_VINDR_ROOT = "./data/vindr"
DEFAULT_MIMIC_ROOT = "./data/mimic"


# ---------------------------------------------------------------------------
# HF parquet loading (VinDr + MIMIC)
# ---------------------------------------------------------------------------
def load_split(hf_dir: str, split: str = "train", source: Optional[str] = None) -> pd.DataFrame:
    """Load a Heal-MedVQA HF parquet split ('train' or 'test'), optionally filtered by source ('vindr'|'mimic')."""
    pattern = os.path.join(hf_dir, "data", f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files matched {pattern}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if source is not None:
        source = source.lower().strip()
        if source not in ("vindr", "mimic"):
            raise ValueError(f"Unknown source {source!r}; expected 'vindr' or 'mimic'")
        df = df[df["source"].str.lower() == source].reset_index(drop=True)
    return df


def load_by_source(hf_dir: str, split: str = "test") -> Dict[str, pd.DataFrame]:
    """Load a split and return {'vindr': df_vindr, 'mimic': df_mimic}."""
    df = load_split(hf_dir, split=split)
    return {
        src: df[df["source"].str.lower() == src].reset_index(drop=True)
        for src in ("vindr", "mimic")
    }


# ---------------------------------------------------------------------------
# HF ID -> patient / study / image path mapping
# ---------------------------------------------------------------------------
def parse_hf_id(source: str, image_id: str) -> Dict[str, Optional[str]]:
    """Map an HF (source, image_id) pair to patient_id, study_id, dicom_id, and relative image path.

    - MIMIC image_id format: 'p10000032_s50414267_<dicom_id>'
      -> patient_id='p10000032', study_id='s50414267', relpath='files/p10/p10000032/s50414267/<dicom_id>.jpg'
    - VinDr image_id format: '<image_hash>'
      -> patient_id='<image_hash>', study_id=None, relpath='<image_hash>.dicom'
    """
    src = source.lower().strip()
    if src == "mimic":
        subject, study, dicom = image_id.split("_", 2)
        return {
            "source": "mimic",
            "patient_id": subject,
            "study_id": study,
            "dicom_id": dicom,
            "relpath": f"files/{subject[:3]}/{subject}/{study}/{dicom}.jpg",
        }
    if src == "vindr":
        return {
            "source": "vindr",
            "patient_id": image_id,
            "study_id": None,
            "dicom_id": image_id,
            "relpath": f"{image_id}.dicom",
        }
    raise ValueError(f"Unknown source {source!r}; expected 'vindr' or 'mimic'")


def get_patient_id(source: str, image_id: str) -> str:
    """Return canonical patient identifier for patient-disjoint splitting/checking."""
    return parse_hf_id(source, image_id)["patient_id"]


def resolve_image_path(
    source: str,
    image_id: str,
    vindr_root: str = DEFAULT_VINDR_ROOT,
    mimic_root: str = DEFAULT_MIMIC_ROOT,
) -> str:
    """Resolve an HF (source, image_id) to an existing image file path on disk."""
    info = parse_hf_id(source, image_id)
    rel = info["relpath"]
    if info["source"] == "mimic":
        candidates = [
            os.path.join(mimic_root, rel),
            os.path.join(mimic_root, rel[len("files/"):]),
        ]
    else:
        candidates = [
            os.path.join(vindr_root, sub, image_id + ext)
            for sub in ("", "train", "test")
            for ext in (".jpg", ".png", ".jpeg", ".dicom", ".dcm")
        ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Image not found for ({source}, {image_id}); tried {candidates[:3]}...")


def load_rgb_image(path: str) -> Image.Image:
    """Load an image path (JPEG/PNG or DICOM) as a PIL RGB Image."""
    if path.lower().endswith((".dicom", ".dcm")):
        import pydicom

        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        arr = (arr - arr.min()) / max(1e-6, arr.max() - arr.min()) * 255.0
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------------------
# COCO-RLE mask decoding -> binary uint8 mask (H, W) in {0, 1}
# ---------------------------------------------------------------------------
def decode_mask(mask_rle, mask_h: int, mask_w: int) -> np.ndarray:
    """Decode COCO-RLE mask encoding into a 2D uint8 binary mask of shape (mask_h, mask_w) with values in {0, 1}."""
    h, w = int(mask_h), int(mask_w)
    if not mask_rle:
        return np.zeros((h, w), dtype=np.uint8)
    from pycocotools import mask as mask_utils

    if isinstance(mask_rle, dict):
        rle = dict(mask_rle)
        if isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("utf-8")
    else:
        counts = mask_rle.encode("utf-8") if isinstance(mask_rle, str) else mask_rle
        rle = {"size": [h, w], "counts": counts}
    m = mask_utils.decode(rle)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Lightweight PyTorch Dataset compatible with train_ds.py's collate_fn
# ---------------------------------------------------------------------------
def preprocess_sam_image(
    img_rgb: np.ndarray,
    image_size: int = 1024,
    medsam_norm: bool = True,
) -> Tuple["torch.Tensor", Tuple[int, int]]:
    """Resize longest side to image_size, normalize (MedSAM [0,1] or SAM ImageNet), and pad bottom-right."""
    import torch
    import torch.nn.functional as F

    h, w = img_rgb.shape[:2]
    scale = image_size / float(max(h, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    pil = Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32)
    if medsam_norm:
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / max(hi - lo, 1e-8)
    else:
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        arr = (arr - mean) / std
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    t = F.pad(t, (0, image_size - nw, 0, image_size - nh))
    return t, (nh, nw)


class HealMedVQADataset:
    """Minimal Heal-MedVQA Dataset plugging directly into train_ds.py's collate_fn."""

    def __init__(
        self,
        hf_dir: str,
        split: str,
        tokenizer,
        vision_tower: str,
        vindr_root: str = DEFAULT_VINDR_ROOT,
        mimic_root: str = DEFAULT_MIMIC_ROOT,
        source: Optional[str] = None,
        image_size: int = 1024,
        medsam_norm: bool = True,
        seg_token: str = "[SEG]",
        inference: bool = False,
    ):
        from transformers import CLIPImageProcessor

        self.df = load_split(hf_dir, split=split, source=source)
        self.tokenizer = tokenizer
        self.clip_processor = CLIPImageProcessor.from_pretrained(vision_tower)
        self.vindr_root = vindr_root
        self.mimic_root = mimic_root
        self.image_size = image_size
        self.medsam_norm = medsam_norm
        self.seg_token = seg_token
        self.inference = inference

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        import torch
        from model.llava import conversation as conversation_lib
        from utils.utils import DEFAULT_IMAGE_TOKEN

        row = self.df.iloc[idx]
        image_path = resolve_image_path(row["source"], row["image_id"], self.vindr_root, self.mimic_root)
        img_pil = load_rgb_image(image_path)
        img_np = np.asarray(img_pil)

        # CLIP input (square-padded with CLIP mean color)
        w, h = img_pil.size
        sq = Image.new("RGB", (max(w, h),) * 2, tuple(int(c * 255) for c in self.clip_processor.image_mean))
        sq.paste(img_pil, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
        image_clip = self.clip_processor.preprocess(sq, return_tensors="pt")["pixel_values"][0]

        # SAM / MedSAM input
        image_sam, resize = preprocess_sam_image(img_np, self.image_size, medsam_norm=self.medsam_norm)

        # Binary mask (1, H, W)
        mask_u8 = decode_mask(row.get("mask_rle"), row.get("mask_h", img_np.shape[0]), row.get("mask_w", img_np.shape[1]))
        masks = torch.from_numpy(mask_u8).unsqueeze(0).float()
        label = torch.ones(mask_u8.shape, dtype=torch.float32) * 255

        # Conversation formatting matching train_ds.py / LISA
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        if self.seg_token != "<seg>":
            answer = answer.replace("<seg>", self.seg_token)

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{question}")
        conv.append_message(conv.roles[1], "" if self.inference else answer)
        conversations = [conv.get_prompt()]

        return (
            image_path,
            image_sam,
            image_clip,
            conversations,
            masks,
            label,
            resize,
            [question],
            [str(row.get("anatomy", ""))],
            self.inference,
        )
