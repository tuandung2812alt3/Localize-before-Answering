"""Evaluate a predictions JSONL file with Llama 3.1 8B label extraction and metrics.py.

Usage:
  python eval.py --pred ./outputs/predictions.jsonl
"""
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M  # noqa: E402

VINDR_DISEASES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis",
]
_DISEASE_ALIASES = {"interstitial lung disease": "ILD", "lung opacification": "Lung Opacity"}
_DISEASE_RE = re.compile(
    "|".join(re.escape(d) for d in sorted(list(VINDR_DISEASES) + list(_DISEASE_ALIASES), key=len, reverse=True)),
    re.IGNORECASE,
)
_CANON_MAP = {**{d.lower(): d for d in VINDR_DISEASES}, **_DISEASE_ALIASES}
_SEG_PREFIX_RE = re.compile(r"^\s*The location of .*? is at\s*(?:<seg>|\[SEG\])\s*\.?\s*", re.IGNORECASE)
_SEG_FALLBACK_RE = re.compile(r"^.*?(?:<seg>|\[SEG\])\s*\.?\s*", re.IGNORECASE)

CLOSED_EXTRACT_SYS = (
    "You are an expert radiologist. You are not given any image. "
    "The only information you have is the text. Determine whether the text answers Yes or No.\n"
    "Rules:\n"
    "- Answer strictly 'Yes', 'No', or 'Uncertain'. No explanation.\n"
    "- If the text does not explicitly state Yes or No (e.g., it is garbled or names a disease instead), answer 'Uncertain'."
)
OPEN_EXTRACT_SYS = (
    "You are an expert doctor. You are not given any image. "
    "The only information you have is the input text. Extract ONLY the disease labels explicitly "
    f"present in the input text, normalized to this allowed set: [{', '.join(VINDR_DISEASES)}].\n"
    "Rules:\n"
    "- Output ONLY a comma-separated list of EVERY matching label that appears in the input text. "
    "Do not skip any label and NEVER output labels absent from the input text.\n"
    "- If the input text states there are no abnormalities or no findings, output 'None'.\n"
    "- Remove anatomy/location words. No explanation.\n"
    "Example 1:\nText: It suffers from Atelectasis, Pulmonary fibrosis, Lung Opacity.\nOutput: Atelectasis, Pulmonary fibrosis, Lung Opacity\n"
    "Example 2:\nText: It has no abnormalities.\nOutput: None"
)


def strip_seg_prefix(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"\s+", " ", text).strip()
    out = _SEG_PREFIX_RE.sub("", s)
    if out == s and ("<seg>" in s.lower() or "[seg]" in s.lower()):
        out = _SEG_FALLBACK_RE.sub("", s)
    return out.strip()


def parse_yes_no(text: str):
    tail = strip_seg_prefix(text)
    if re.search(r"\buncertain\b", tail, re.IGNORECASE):
        return None
    m = re.search(r"\b(yes|no)\b", tail, re.IGNORECASE)
    return m.group(1).capitalize() if m else None


def parse_diseases(text: str):
    tail = strip_seg_prefix(text)
    if re.fullmatch(r"\s*(none|no finding|no abnormalities|out of list)\.?\s*", tail, re.IGNORECASE):
        return set()
    return {_CANON_MAP[m.lower()] for m in _DISEASE_RE.findall(tail)}


class LlamaLabelExtractor:
    """Deduplicated batched Llama 3.1 8B Instruct label extractor."""

    def __init__(self, model_name: str = "NousResearch/Meta-Llama-3.1-8B-Instruct", bs: int = 32):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.bs = max(1, bs)
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda"
        ).eval()

    def _run(self, sys_prompt: str, texts: List[str], max_new_tokens: int) -> Dict[str, str]:
        uniq = sorted({strip_seg_prefix(t) for t in texts})
        prompts = [
            self.tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Text: {u}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for u in uniq
        ]
        outs = []
        with torch.inference_mode():
            for i in range(0, len(prompts), self.bs):
                enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True).to(self.lm.device)
                in_len = enc["input_ids"].shape[1]
                gen = self.lm.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=self.tok.pad_token_id,
                )
                for seq in gen[:, in_len:]:
                    outs.append(self.tok.decode(seq, skip_special_tokens=True).strip())
        return dict(zip(uniq, outs))

    def extract_closed(self, texts: List[str]):
        m = self._run(CLOSED_EXTRACT_SYS, texts, max_new_tokens=8)
        return [parse_yes_no(m[strip_seg_prefix(t)]) for t in texts]

    def extract_open(self, texts: List[str]):
        m = self._run(OPEN_EXTRACT_SYS, texts, max_new_tokens=48)
        return [parse_diseases(m[strip_seg_prefix(t)]) for t in texts]


def score_predictions(rows: List[Dict[str, Any]], extractor: Optional[LlamaLabelExtractor] = None) -> Dict[str, Any]:
    closed_idx = [i for i, r in enumerate(rows) if str(r["question_type"]).startswith("closed")]
    open_idx = [i for i, r in enumerate(rows) if not str(r["question_type"]).startswith("closed")]
    if extractor is not None:
        c_preds = extractor.extract_closed([rows[i]["pred"] for i in closed_idx]) if closed_idx else []
        o_preds = extractor.extract_open([rows[i]["pred"] for i in open_idx]) if open_idx else []
        o_golds = extractor.extract_open([rows[i]["answer"] for i in open_idx]) if open_idx else []
    else:
        c_preds = [parse_yes_no(rows[i]["pred"]) for i in closed_idx]
        o_preds = [parse_diseases(rows[i]["pred"]) for i in open_idx]
        o_golds = [parse_diseases(rows[i]["answer"]) for i in open_idx]

    labels = {}
    for i, pv in zip(closed_idx, c_preds):
        r = rows[i]
        g, p = labels.setdefault((r["source"], "closed"), ([], []))
        g.append("Yes" if r["question_type"] == "closed_yes" else "No")
        p.append(pv)
    for i, gv, pv in zip(open_idx, o_golds, o_preds):
        r = rows[i]
        g, p = labels.setdefault((r["source"], "open"), ([], []))
        g.append(gv)
        p.append(pv)
    return {"n": len(rows), "metrics": M.score_all(labels)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="Path to predictions.jsonl produced by infer.py")
    p.add_argument("--extractor_model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--extractor_bs", type=int, default=32)
    args = p.parse_args()

    with open(args.pred, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    extractor = LlamaLabelExtractor(args.extractor_model, bs=args.extractor_bs)
    summary = score_predictions(rows, extractor=extractor)

    print(f"=== Evaluation (n={summary['n']}) ===")
    for group, m in summary["metrics"].items():
        print(f"  {group:13s} | F1={m['f1']:.4f} | Precision={m['precision']:.4f} | Recall={m['recall']:.4f}")


if __name__ == "__main__":
    main()
