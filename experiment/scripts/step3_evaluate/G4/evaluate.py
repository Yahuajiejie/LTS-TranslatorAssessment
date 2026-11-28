#!/usr/bin/env python3
"""
G4 Independent Evaluation Script — Noise-Consistency Evaluation (JFLEG Paired Inputs)
=====================================================================================
- Input  (read-only): ./experiment/results/group4_translated.csv
- Output directory  : ./experiment/quality/G4/
- Evaluation logic  : Paired Output Consistency (`google_zh` vs. `google_clean_zh`)
    1) chrF++ consistency (sacrebleu word_order=2)
    2) BERTScore-F1 consistency (Chinese pretrained model: bert-base-chinese)
    3) Exact byte-identical output match count & rate
- IMPORTANT METHODOLOGICAL DISTINCTION:
    Unlike G0-G3 (which compare against a human Chinese reference `ref_cn`), G4 measures
    the similarity between two Google Translate outputs on erroneous vs. corrected English
    inputs. This captures output stability under noise ONLY — it does NOT prove translation
    correctness and must NEVER be ranked alongside G0-G3 reference scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

STEP3_DIR = Path(__file__).resolve().parents[1]
if str(STEP3_DIR) not in sys.path:
    sys.path.insert(0, str(STEP3_DIR))

import pandas as pd

from common.audit_utils import audit_paired_noise_group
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
    compute_sentence_chrf_pp,
    summarize_series,
)

GROUP_KEY = "G4"
INPUT_FILE = "group4_translated.csv"
OUT_DIR = QUALITY_DIR / GROUP_KEY


def main() -> None:
    print(f"=== [{GROUP_KEY}] Evaluating {INPUT_FILE} (Noise Consistency: google_zh vs. google_clean_zh) ===")
    cfg = load_config()
    chrf_cfg = cfg["chrf"]
    bs_cfg = cfg["bertscore"]
    top_k = int(cfg["top_k_lowest"])

    # 1. Read G4 paired data independently (read-only)
    _, rows = read_csv_rows(RESULTS_DIR / INPUT_FILE)
    audit_info = audit_paired_noise_group(GROUP_KEY, INPUT_FILE, rows)

    # 2. Extract paired Google Translate outputs (erroneous input vs. human-corrected input)
    noisy_zh = [r["google_zh"] for r in rows]
    clean_zh = [r["google_clean_zh"] for r in rows]

    # 3. Compute chrF++ consistency & BERTScore-F1 consistency separately
    chrf_cons = compute_sentence_chrf_pp(
        hyps=noisy_zh,
        refs=clean_zh,
        word_order=chrf_cfg["word_order"],
        beta=chrf_cfg["beta"],
        remove_cjk_spaces=chrf_cfg["remove_cjk_internal_whitespace"],
    )
    scorer, bert_meta = build_chinese_bert_scorer(cfg)
    bs_cons = compute_bertscore_f1(
        scorer=scorer, hyps=noisy_zh, refs=clean_zh, batch_size=bs_cfg["batch_size"]
    )

    # 4. Build G4 pair-level DataFrame (keeping both inputs & both outputs)
    records = []
    for r, sc_chrf, sc_bs in zip(rows, chrf_cons, bs_cons):
        records.append(
            {
                "id": r["id"],
                "source_en": r["source_en"],
                "source_en_clean": r["source_en_clean"],
                "error_types": r["error_types"],
                "edit_count": int(r["edit_count"]),
                "word_count": int(r["word_count"]),
                "google_zh": r["google_zh"],
                "google_clean_zh": r["google_clean_zh"],
                "exact_output_match": r["google_zh"].strip() == r["google_clean_zh"].strip(),
                "chrf_pp_consistency": sc_chrf,
                "bertscore_f1_consistency": sc_bs,
            }
        )
    df_g4 = pd.DataFrame(records)
    write_csv_df(df_g4, OUT_DIR / "consistency_scores.csv")

    # 5. Compute G4 consistency summary (with explicit caveat)
    chrf_stats = summarize_series(df_g4["chrf_pp_consistency"], decimals=4)
    bs_stats = summarize_series(df_g4["bertscore_f1_consistency"], decimals=6)
    exact_cnt = int(df_g4["exact_output_match"].sum())

    df_sum = pd.DataFrame(
        [
            {
                "group": GROUP_KEY,
                "metric_scope": "Output Consistency Only (google_zh vs google_clean_zh; does NOT prove correctness)",
                "n_pairs": len(df_g4),
                "exact_output_match_count": exact_cnt,
                "exact_output_match_rate": round(exact_cnt / len(df_g4), 4),
                "chrf_pp_consistency_mean": chrf_stats["mean"],
                "chrf_pp_consistency_std": chrf_stats["std"],
                "chrf_pp_consistency_median": chrf_stats["median"],
                "chrf_pp_consistency_min": chrf_stats["min"],
                "chrf_pp_consistency_max": chrf_stats["max"],
                "bertscore_f1_consistency_mean": bs_stats["mean"],
                "bertscore_f1_consistency_std": bs_stats["std"],
                "bertscore_f1_consistency_median": bs_stats["median"],
                "bertscore_f1_consistency_min": bs_stats["min"],
                "bertscore_f1_consistency_max": bs_stats["max"],
            }
        ]
    )
    write_csv_df(df_sum, OUT_DIR / "summary.csv")

    # 6. Export G4 lowest consistency Top 15 per metric
    write_csv_df(
        df_g4.sort_values("chrf_pp_consistency", ascending=True).head(top_k),
        OUT_DIR / "lowest15_chrf_consistency.csv",
    )
    write_csv_df(
        df_g4.sort_values("bertscore_f1_consistency", ascending=True).head(top_k),
        OUT_DIR / "lowest15_bertscore_consistency.csv",
    )

    # 7. Save G4 audit & runtime snapshot
    audit_payload = {
        "audit": audit_info,
        "runtime": collect_runtime_snapshot(cfg, bert_meta),
    }
    write_json(audit_payload, OUT_DIR / "audit.json")

    print(
        f"  [{GROUP_KEY} consistency summary] n={len(df_g4)} | exact_match={exact_cnt} | "
        f"chrF++={chrf_stats['mean']:.4f} (±{chrf_stats['std']:.4f}) | "
        f"BERTScore-F1={bs_stats['mean']:.6f} (±{bs_stats['std']:.6f})"
    )


if __name__ == "__main__":
    main()
