"""Atomic metric computation functions: chrF++, Chinese BERTScore-F1, and basic summary stats."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import torch
from bert_score import BERTScorer
from sacrebleu.metrics import CHRF

CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def normalize_zh_for_chrf(text: str, remove_cjk_spaces: bool = True) -> str:
    """In-memory normalization removing subtitle line-break spaces between adjacent Chinese chars."""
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


def summarize_series(series: pd.Series, decimals: int = 4) -> dict[str, float]:
    """Return mean, sample std (ddof=1), median, min, max for a single metric series."""
    return {
        "mean": round(float(series.mean()), decimals),
        "std": round(float(series.std(ddof=1)), decimals),
        "median": round(float(series.median()), decimals),
        "min": round(float(series.min()), decimals),
        "max": round(float(series.max()), decimals),
    }
