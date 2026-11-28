#!/usr/bin/env python3
"""
G0 Independent Evaluation Script — Control Group (FLORES-200 Formal Prose)
==========================================================================
- Input  (read-only): ./experiment/results/control_translated.csv
- Output directory  : ./experiment/quality/G0/
- Evaluation logic  : Reference-based (google_zh vs. ref_cn, plus source_en for COMET-DA)
    1) chrF++       (sacrebleu word_order=2, beta=2)
    2) BERTScore-F1 (Chinese pretrained model: bert-base-chinese)
    3) COMET-DA     (Unbabel/wmt22-comet-da; pass --skip-comet on non-COMET environments)
  Note: Metrics are reported separately and never combined into a composite score.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

STEP3_DIR = Path(__file__).resolve().parents[1]
if str(STEP3_DIR) not in sys.path:
    sys.path.insert(0, str(STEP3_DIR))

import numpy as np
import pandas as pd

from common.audit_utils import audit_reference_group
from common.io_utils import (
    QUALITY_DIR,
    RESULTS_DIR,
    collect_runtime_snapshot,
    load_config,
    read_csv_rows,
    write_csv_df,
    write_json,
)
from common.metrics import (
    build_chinese_bert_scorer,
    compute_bertscore_f1,
    compute_comet_da,
    compute_sentence_chrf_pp,
    summarize_series,
)

GROUP_KEY = "G0"
INPUT_FILE = "control_translated.csv"
OUT_DIR = QUALITY_DIR / GROUP_KEY


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Evaluate {GROUP_KEY} translations.")
    parser.add_argument("--skip-comet", action="store_true", help="Skip COMET-DA scoring.")
    args = parser.parse_args()

    print(f"=== [{GROUP_KEY}] Evaluating {INPUT_FILE} (Reference-Based: google_zh vs. ref_cn) ===")
    cfg = load_config()
    gmeta = cfg["groups"][GROUP_KEY]
    chrf_cfg = cfg["chrf"]
    bs_cfg = cfg["bertscore"]
    top_k = int(cfg["top_k_lowest"])

    # 1. Read G0 data independently (read-only)
    _, rows = read_csv_rows(RESULTS_DIR / INPUT_FILE)
    audit_info = audit_reference_group(GROUP_KEY, INPUT_FILE, rows)

    # 2. Extract source, hypothesis & reference lists explicitly
    srcs = [r["source_en"] for r in rows]
    hyps = [r["google_zh"] for r in rows]
    refs = [r["ref_cn"] for r in rows]

    # 3. Compute chrF++, Chinese BERTScore-F1, and COMET-DA separately
    chrf_scores = compute_sentence_chrf_pp(
        hyps=hyps,
        refs=refs,
        word_order=chrf_cfg["word_order"],
        beta=chrf_cfg["beta"],
        remove_cjk_spaces=chrf_cfg["remove_cjk_internal_whitespace"],
    )
    scorer, bert_meta = build_chinese_bert_scorer(cfg)
    bs_scores = compute_bertscore_f1(
        scorer=scorer, hyps=hyps, refs=refs, batch_size=bs_cfg["batch_size"]
    )

    comet_scores: list[float] | None = None
    comet_meta: dict = {"status": "skipped_by_flag"}
    if not args.skip_comet:
        comet_scores, comet_meta = compute_comet_da(srcs=srcs, mts=hyps, refs=refs, cfg=cfg)

    # 4. Build G0 sentence-level DataFrame (preserving native FLORES metadata: split/domain/topic)
    records = []
    for idx, (r, sc_chrf, sc_bs) in enumerate(zip(rows, chrf_scores, bs_scores)):
        rec = {
            "group": GROUP_KEY,
            "group_label": gmeta["label"],
            "id": r["id"],
            "source_en": r["source_en"],
            "ref_cn": r["ref_cn"],
            "google_zh": r["google_zh"],
            "split": r.get("split", ""),
            "domain": r.get("domain", ""),
            "topic": r.get("topic", ""),
            "corpus_source": r["corpus_source"],
            "word_count": int(r["word_count"]),
            "chrf_pp": sc_chrf,
            "bertscore_f1": sc_bs,
            "comet_da": comet_scores[idx] if comet_scores is not None else np.nan,
        }
        records.append(rec)
    df_sent = pd.DataFrame(records)
    write_csv_df(df_sent, OUT_DIR / "sentence_scores.csv")

    # 5. Compute G0 summary stats (Mean, SD, Median, IQR, Min, Max per metric)
    chrf_stats = summarize_series(df_sent["chrf_pp"], decimals=4)
    bs_stats = summarize_series(df_sent["bertscore_f1"], decimals=6)
    comet_stats = summarize_series(df_sent["comet_da"], decimals=6)
    df_sum = pd.DataFrame(
        [
            {
                "group": GROUP_KEY,
                "group_label": gmeta["label"],
                "n": len(df_sent),
                "chrf_pp_mean": chrf_stats["mean"],
                "chrf_pp_std": chrf_stats["std"],
                "chrf_pp_median": chrf_stats["median"],
                "chrf_pp_iqr": chrf_stats["iqr"],
                "chrf_pp_min": chrf_stats["min"],
                "chrf_pp_max": chrf_stats["max"],
                "bertscore_f1_mean": bs_stats["mean"],
                "bertscore_f1_std": bs_stats["std"],
                "bertscore_f1_median": bs_stats["median"],
                "bertscore_f1_iqr": bs_stats["iqr"],
                "bertscore_f1_min": bs_stats["min"],
                "bertscore_f1_max": bs_stats["max"],
                "comet_da_mean": comet_stats["mean"],
                "comet_da_std": comet_stats["std"],
                "comet_da_median": comet_stats["median"],
                "comet_da_iqr": comet_stats["iqr"],
                "comet_da_min": comet_stats["min"],
                "comet_da_max": comet_stats["max"],
            }
        ]
    )
    write_csv_df(df_sum, OUT_DIR / "summary.csv")

    # 6. Export G0 lowest Top 15 per metric
    write_csv_df(df_sent.sort_values("chrf_pp", ascending=True).head(top_k), OUT_DIR / "lowest15_chrf.csv")
    write_csv_df(df_sent.sort_values("bertscore_f1", ascending=True).head(top_k), OUT_DIR / "lowest15_bertscore.csv")
    if comet_scores is not None:
        write_csv_df(df_sent.sort_values("comet_da", ascending=True).head(top_k), OUT_DIR / "lowest15_comet.csv")

    # 7. Save G0 audit & runtime snapshot
    audit_payload = {
        "audit": audit_info,
        "runtime": collect_runtime_snapshot(cfg, bert_meta, comet_meta),
    }
    write_json(audit_payload, OUT_DIR / "audit.json")

    comet_str = f" | COMET-DA={comet_stats['mean']:.4f} (±{comet_stats['std']:.4f})" if comet_scores is not None else " | COMET-DA=skipped"
    print(
        f"  [{GROUP_KEY} summary] n={len(df_sent)} | "
        f"chrF++={chrf_stats['mean']:.4f} (±{chrf_stats['std']:.4f}) | "
        f"BERTScore-F1={bs_stats['mean']:.6f} (±{bs_stats['std']:.6f}){comet_str}"
    )


if __name__ == "__main__":
    main()
