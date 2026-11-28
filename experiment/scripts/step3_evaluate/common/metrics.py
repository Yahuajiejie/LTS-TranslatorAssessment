"""Atomic metric computation functions: chrF++, Chinese BERTScore-F1, COMET-DA, CometKiwi QE."""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from bert_score import BERTScorer
from sacrebleu.metrics import CHRF

CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def normalize_zh_for_chrf(text: str, remove_cjk_spaces: bool = True) -> str:
    """In-memory normalization directly removing spaces between adjacent Chinese characters."""
    s = (text or "").strip()
    if remove_cjk_spaces:
        s = CJK_SPACE_RE.sub("", s)
    return re.sub(r"\s+", " ", s)


def compute_sentence_chrf_pp(
    hyps: list[str],
    refs: list[str],
    word_order: int = 2,
    beta: int = 2,
    remove_cjk_spaces: bool = True,
) -> list[float]:
    """Compute sentence-level chrF++ scores independently for each (hypothesis, reference) pair."""
    metric = CHRF(word_order=word_order, beta=beta)
    scores: list[float] = []
    for h, r in zip(hyps, refs):
        h_norm = normalize_zh_for_chrf(h, remove_cjk_spaces=remove_cjk_spaces)
        r_norm = normalize_zh_for_chrf(r, remove_cjk_spaces=remove_cjk_spaces)
        scores.append(round(float(metric.sentence_score(h_norm, [r_norm]).score), 4))
    return scores


def select_torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_chinese_bert_scorer(cfg: dict[str, Any]) -> tuple[BERTScorer, dict[str, Any]]:
    """Explicitly initialize Chinese BERTScore with bert-base-chinese (never English default)."""
    bcfg = cfg["bertscore"]
    device = select_torch_device()
    print(f"  [loading BERTScore] model={bcfg['model_type']} on device={device} ...")
    scorer = BERTScorer(
        model_type=bcfg["model_type"],
        lang=bcfg["lang"],
        rescale_with_baseline=bcfg["rescale_with_baseline"],
        device=device,
    )
    tok = scorer._tokenizer
    meta = {
        "model_type": bcfg["model_type"],
        "lang": bcfg["lang"],
        "num_layers": int(scorer.num_layers),
        "rescale_with_baseline": bool(bcfg["rescale_with_baseline"]),
        "tokenizer_class": tok.__class__.__name__,
        "tokenizer_vocab_size": int(getattr(tok, "vocab_size", -1)),
        "tokenizer_name_or_path": str(getattr(tok, "name_or_path", bcfg["model_type"])),
        "device_used": device,
    }
    return scorer, meta


def compute_bertscore_f1(
    scorer: BERTScorer, hyps: list[str], refs: list[str], batch_size: int = 32
) -> list[float]:
    """Compute sentence-level BERTScore-F1 using the initialized Chinese scorer."""
    _, _, f1 = scorer.score(hyps, refs, batch_size=batch_size, verbose=False)
    return [round(float(x), 6) for x in f1.tolist()]


def _load_comet_model(model_name: str) -> tuple[Any, str]:
    """Load an Unbabel COMET checkpoint via `unbabel-comet`."""
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "Package `unbabel-comet` is not installed in this Python environment. "
            "Install it on your RTX 5090 environment (`pip install -r requirements_5090.txt`) "
            "or run with `--skip-comet`."
        ) from exc

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"  [loading COMET] downloading/loading {model_name} ...")
    try:
        ckpt_path = download_model(model_name)
    except Exception as exc:
        hint = (
            f"Failed to download `{model_name}`. If this is a gated model (e.g. wmt22-cometkiwi-da), "
            f"accept the license at https://huggingface.co/{model_name} and run `huggingface-cli login` "
            f"(or set environment variable HF_TOKEN). Original error: {exc}"
        )
        if not hf_token:
            hint += " [HF_TOKEN env var is currently unset]"
        raise RuntimeError(hint) from exc

    model = load_from_checkpoint(ckpt_path)
    return model, str(ckpt_path)


def compute_comet_da(
    srcs: list[str],
    mts: list[str],
    refs: list[str],
    cfg: dict[str, Any],
) -> tuple[list[float], dict[str, Any]]:
    """Compute reference-based COMET-DA (src, mt, ref) scores for G0-G3."""
    ccfg = cfg["comet"]
    model_name = ccfg["da_model"]
    batch_size = int(ccfg.get("batch_size", 32))
    gpus = 1 if torch.cuda.is_available() else 0

    model, ckpt_path = _load_comet_model(model_name)
    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(srcs, mts, refs)]
    # num_workers=0 ensures crash-free execution on Windows & macOS as well as Ubuntu
    out = model.predict(data, batch_size=batch_size, gpus=gpus, num_workers=0)
    scores = [round(float(x), 6) for x in out.scores]
    meta = {
        "status": "computed",
        "model_name": model_name,
        "checkpoint_path": ckpt_path,
        "mode": "reference_based_DA (src, mt, ref)",
        "batch_size": batch_size,
        "gpus": gpus,
        "system_score": round(float(out.system_score), 6),
    }
    return scores, meta


def compute_cometkiwi_qe(
    srcs: list[str],
    mts: list[str],
    cfg: dict[str, Any],
    label: str = "QE",
) -> tuple[list[float], dict[str, Any]]:
    """Compute reference-free CometKiwi QE (src, mt) scores (used for G4)."""
    ccfg = cfg["comet"]
    model_name = ccfg["qe_model"]
    batch_size = int(ccfg.get("batch_size", 32))
    gpus = 1 if torch.cuda.is_available() else 0

    model, ckpt_path = _load_comet_model(model_name)
    data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
    out = model.predict(data, batch_size=batch_size, gpus=gpus, num_workers=0)
    scores = [round(float(x), 6) for x in out.scores]
    meta = {
        "status": "computed",
        "model_name": model_name,
        "checkpoint_path": ckpt_path,
        "mode": f"reference_free_QE ({label})",
        "batch_size": batch_size,
        "gpus": gpus,
        "system_score": round(float(out.system_score), 6),
    }
    return scores, meta


def summarize_series(series: pd.Series, decimals: int = 4) -> dict[str, float]:
    """Return mean, sample std (ddof=1), median, q1, q3, iqr, min, max for a metric series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return {k: float("nan") for k in ("mean", "std", "median", "q1", "q3", "iqr", "min", "max")}
    q1 = float(np.percentile(clean, 25))
    q3 = float(np.percentile(clean, 75))
    return {
        "mean": round(float(clean.mean()), decimals),
        "std": round(float(clean.std(ddof=1)), decimals) if len(clean) > 1 else 0.0,
        "median": round(float(clean.median()), decimals),
        "q1": round(q1, decimals),
        "q3": round(q3, decimals),
        "iqr": round(q3 - q1, decimals),
        "min": round(float(clean.min()), decimals),
        "max": round(float(clean.max()), decimals),
    }
