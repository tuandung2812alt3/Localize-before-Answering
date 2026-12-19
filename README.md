# [IJCAI'25] LOBA — Localizing Before Answering: A Benchmark for Grounded Medical Visual Question Answering

This repository contains the official code for **LOBA**, accepted at **IJCAI 2025**.

> **Paper:** [Localizing Before Answering: A Benchmark for Grounded Medical Visual Question Answering](https://arxiv.org/abs/2505.00744)  
> **Dataset:** [tuandung2812/Heal-MedVQA](https://huggingface.co/datasets/tuandung2812/Heal-MedVQA)

**LOBA** introduces a grounded medical VQA benchmark (**HEAL-MedVQA**) that first localizes relevant anatomical regions in a medical image before generating a textual answer. The benchmark is built on **MIMIC-CXR** and **VinDr-CXR**, providing paired segmentation masks with clinical questions and answers.

---

## Environment Setup

### 1. Create environment
```bash
conda create -n loba python=3.10 -y
conda activate loba
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

---

## Dataset Preparation (HEAL-MedVQA)

### Data Annotation
Download the annotations (image IDs, questions, answers, and anatomical segmentation masks) from HuggingFace:
- [https://huggingface.co/datasets/tuandung2812/Heal-MedVQA](https://huggingface.co/datasets/tuandung2812/Heal-MedVQA)

### Download MIMIC-CXR
Obtain usage permission and download **MIMIC-CXR** from PhysioNet:
- [https://physionet.org/content/mimic-cxr/2.1.0/](https://physionet.org/content/mimic-cxr/2.1.0/)

### Download VinDr-CXR
Obtain usage permission and download **VinDr-CXR** from PhysioNet (or Kaggle):
- [https://physionet.org/content/vindr-cxr/1.0.0/](https://physionet.org/content/vindr-cxr/1.0.0/)

### Reading the HuggingFace Dataset (`read_data.py`)
Each row stores `source` (`"mimic"` or `"vindr"`), `image_id`, `mask_rle`, `mask_h`, and `mask_w`:

- **ID encoding & image mapping:**
  - *MIMIC-CXR* (`source == "mimic"`): `image_id` is `<subject_id>_<study_id>_<dicom_id>` (e.g. `p10000032_s50414267_02aa804e-...`), where `<subject_id>` is the patient ID. Maps to `files/<subject_id[:3]>/<subject_id>/<study_id>/<dicom_id>.jpg` under the MIMIC-CXR-JPG root.
  - *VinDr-CXR* (`source == "vindr"`): `image_id` is the VinDr image hash (also the patient ID). Maps to `<image_id>.dicom` (or `.jpg`/`.png`) under the VinDr root (`train/` or `test/`).
- **Mask encoding & decoding:** `mask_rle` is a compressed **COCO-RLE** string paired with `(mask_h, mask_w)`. Decode via `pycocotools.mask.decode({"size": [mask_h, mask_w], "counts": mask_rle.encode("utf-8")})` (wrapped by `decode_mask`) to obtain a `(mask_h, mask_w)` `uint8` binary mask in `{0, 1}`.

```python
from read_data import load_split, load_by_source, parse_hf_id, resolve_image_path, decode_mask

# Load train/test split (all sources or filtered by 'vindr' / 'mimic')
df = load_split("/path/to/Heal-MedVQA", split="test")
by_source = load_by_source("/path/to/Heal-MedVQA", split="test")  # {"vindr": ..., "mimic": ...}

row = df.iloc[0]
# Map HF image_id -> patient_id, study_id, dicom_id, relative path, and local file path
info = parse_hf_id(row["source"], row["image_id"])
img_path = resolve_image_path(row["source"], row["image_id"], vindr_root="./data/vindr", mimic_root="./data/mimic")

# Decode COCO-RLE mask_rle -> uint8 binary mask of shape (mask_h, mask_w) in {0, 1}
mask = decode_mask(row["mask_rle"], row["mask_h"], row["mask_w"])
```

Pass `--hf_dir /path/to/Heal-MedVQA --vindr_root ./data/vindr --mimic_root ./data/mimic` directly to `train_ds.py` or `infer.py` to train and evaluate on the HuggingFace parquet format.

---

## Model Weights

### SAM ViT-H
Download the SAM ViT-H checkpoint from:
```
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

---

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python train_ds.py \
  --vision_pretrained /path/to/sam_vit_h_4b8939.pth \
  --data_root ./dataset/healmed_vqa \
  --model_dir ./model
```

---

## Inference

Inference is handled by `infer.py`.

### Basic command
```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --model_path /path/to/loba_model \
  --vision_pretrained /path/to/sam_vit_h_4b8939.pth \
  --data_root ./dataset/healmed_vqa \
  --output_dir ./outputs
```

---

## Outputs

Running inference saves textual predictions to `predictions.jsonl` (one JSON object per line):

```json
{"idx": 0, "id": "0_p10000980_s54577367_...", "source": "mimic", "question_type": "closed_yes", "question": "Does the right lower lung have pleural effusion?", "answer": "The location of Right lower lung is at <seg>. The answer is Yes", "pred": "The location of Right lower lung is at <seg>. The answer is Yes", "highlight_patches": 0, "alpha": 0.5, "beta": 2.0}
```

Key fields used by `eval.py`:
- `id`: unique `question_id` from the dataset
- `source`: `"mimic"` or `"vindr"`
- `question_type`: `"closed_yes"`, `"closed_no"`, `"open_abnormal"`, or `"open_normal"`
- `answer`: ground-truth answer string
- `pred`: model-generated prediction string

---

## Evaluation

Evaluate the inference results from `predictions.jsonl` (printed to stdout):

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py --pred ./outputs/predictions.jsonl
```

---

## Acknowledgements

This codebase is built upon [LISA](https://github.com/dvlab-research/LISA) (Lai et al., CVPR 2024). We thank the LISA authors for open-sourcing their training and model implementation.



