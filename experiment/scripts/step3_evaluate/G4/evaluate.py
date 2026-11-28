#!/usr/bin/env python3
"""
G4 Independent Evaluation Script — Noise Consistency & Reference-Free QE (JFLEG Paired)
=======================================================================================
- Input  (read-only): ./experiment/results/group4_translated.csv
- Output directory  : ./experiment/quality/G4/
- Evaluation logic  : TWO strictly distinct dimensions (never ranked with G0-G3):
    A. Output Consistency (`google_zh` vs. `google_clean_zh` — measures stability ONLY):
       1) chrF++ consistency (sacrebleu word_order=2)
       2) BERTScore-F1 consistency (Chinese pretrained model: bert-base-chinese)
       3) Exact byte-identical output match count & rate
    B. Reference-Free Quality Estimation (`Unbabel/wmt22-cometkiwi-da`, optional on GPU):
       1) `cometkiwi_noisy_qe`: QE(src=source_en_clean, mt=google_zh)
          — estimated quality of Google's translation of the ERRONEOUS sentence judged
            against the learner's intended clean meaning (`source_en_clean`).
       2) `cometkiwi_clean_qe`: QE(src=source_en_clean, mt=google_clean_zh)
          — estimated quality of Google's translation of the CORRECTED sentence.
       3) `cometkiwi_delta`: `cometkiwi_noisy_qe - cometkiwi_clean_qe`
          — direct quality impact of surface input noise.
       Note: `wmt22-cometkiwi-da` is a gated HF model; pass `--skip-comet` if unavailable.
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
    compute_cometkiwi_qe,
    compute_sentence_chrf_pp,
    summarize_series,
)

GROUP_KEY = "G4"
INPUT_FILE = "group4_translated.csv"
OUT_DIR = QUALITY_DIR / GROUP_KEY


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Evaluate {GROUP_KEY} paired noisy inputs.")
    parser.add_argument("--skip-comet", action="store_true", help="Skip CometKiwi QE scoring.")
    args = parser.parse_args()

    print(f"=== [{GROUP_KEY}] Evaluating {INPUT_FILE} (Consistency + Reference-Free CometKiwi QE) ===")
    cfg = load_config()
    chrf_cfg = cfg["chrf"]
    bs_cfg = cfg["bertscore"]
    top_k = int(cfg["top_k_lowest"])

    # 1. Read G4 paired data independently (read-only)
    _, rows = read_csv_rows(RESULTS_DIR / INPUT_FILE)
    audit_info = audit_paired_noise_group(GROUP_KEY, INPUT_FILE, rows)

    # 2. Extract paired inputs and outputs
    clean_srcs = [r["source_en_clean"] for r in rows]
    noisy_zh = [r["google_zh"] for r in rows]
    clean_zh = [r["google_clean_zh"] for r in rows]

    # 3A. Compute output consistency metrics (`google_zh` vs. `google_clean_zh`)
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

    # 3B. Compute reference-free CometKiwi QE (if enabled & authorized)
    qe_noisy: list[float] | None = None
    qe_clean: list[float] | None = None
    comet_meta: dict = {"status": "skipped_by_flag"}
    if not args.skip_comet:
        try:
            qe_noisy, meta_n = compute_cometkiwi_qe(
                srcs=clean_srcs, mts=noisy_zh, cfg=cfg, label="noisy_mt_vs_clean_src"
            )
            qe_clean, meta_c = compute_cometkiwi_qe(
                srcs=clean_srcs, mts=clean_zh, cfg=cfg, label="clean_mt_vs_clean_src"
            )
            comet_meta = {
                "status": "computed",
                "model_name": meta_n["model_name"],
                "checkpoint_path": meta_n["checkpoint_path"],
                "batch_size": meta_n["batch_size"],
                "gpus": meta_n["gpus"],
                "noisy_mt_system_score": meta_n["system_score"],
                "clean_mt_system_score": meta_c["system_score"],
                "evaluation_note": (
                    "Both google_zh (noisy input) and google_clean_zh (corrected input) are evaluated "
                    "against source_en_clean (writer's intended English meaning) to measure noise-induced quality drop."
                ),
            }
        except RuntimeError as exc:
            print(f"  [warning] CometKiwi QE skipped for G4: {exc}")
            comet_meta = {"status": "skipped_error", "error": str(exc)}

    # 4. Build G4 pair-level DataFrame
    records = []
    for idx, (r, sc_chrf, sc_bs) in enumerate(zip(rows, chrf_cons, bs_cons)):
        qn = qe_noisy[idx] if qe_noisy is not None else np.nan
        qc = qe_clean[idx] if qe_clean is not None else np.nan
        qd = round(qn - qc, 6) if (qe_noisy is not None and qe_clean is not None) else np.nan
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
                "cometkiwi_noisy_qe": qn,
                "cometkiwi_clean_qe": qc,
                "cometkiwi_delta": qd,
            }
        )
    df_g4 = pd.DataFrame(records)
    write_csv_df(df_g4, OUT_DIR / "consistency_scores.csv")

    # 5. Compute G4 summary (consistency & QE strictly separated)
    chrf_stats = summarize_series(df_g4["chrf_pp_consistency"], decimals=4)
    bs_stats = summarize_series(df_g4["bertscore_f1_consistency"], decimals=6)
    qn_stats = summarize_series(df_g4["cometkiwi_noisy_qe"], decimals=6)
    qc_stats = summarize_series(df_g4["cometkiwi_clean_qe"], decimals=6)
    qd_stats = summarize_series(df_g4["cometkiwi_delta"], decimals=6)
    exact_cnt = int(df_g4["exact_output_match"].sum())

    df_sum = pd.DataFrame(
        [
            {
                "group": GROUP_KEY,
                "metric_scope": "Part B Independent: Consistency (stability only) + Reference-Free CometKiwi QE (never ranked with G0-G3)",
                "n_pairs": len(df_g4),
                "exact_output_match_count": exact_cnt,
                "exact_output_match_rate": round(exact_cnt / len(df_g4), 4),
                "chrf_pp_consistency_mean": chrf_stats["mean"],
                "chrf_pp_consistency_std": chrf_stats["std"],
                "chrf_pp_consistency_median": chrf_stats["median"],
                "chrf_pp_consistency_iqr": chrf_stats["iqr"],
                "chrf_pp_consistency_min": chrf_stats["min"],
                "chrf_pp_consistency_max": chrf_stats["max"],
                "bertscore_f1_consistency_mean": bs_stats["mean"],
                "bertscore_f1_consistency_std": bs_stats["std"],
                "bertscore_f1_consistency_median": bs_stats["median"],
                "bertscore_f1_consistency_iqr": bs_stats["iqr"],
                "bertscore_f1_consistency_min": bs_stats["min"],
                "bertscore_f1_consistency_max": bs_stats["max"],
                "cometkiwi_noisy_qe_mean": qn_stats["mean"],
                "cometkiwi_noisy_qe_std": qn_stats["std"],
                "cometkiwi_noisy_qe_median": qn_stats["median"],
                "cometkiwi_noisy_qe_iqr": qn_stats["iqr"],
                "cometkiwi_clean_qe_mean": qc_stats["mean"],
                "cometkiwi_clean_qe_std": qc_stats["std"],
                "cometkiwi_clean_qe_median": qc_stats["median"],
                "cometkiwi_clean_qe_iqr": qc_stats["iqr"],
                "cometkiwi_delta_mean": qd_stats["mean"],
                "cometkiwi_delta_std": qd_stats["std"],
                "cometkiwi_delta_median": qd_stats["median"],
                "cometkiwi_delta_iqr": qd_stats["iqr"],
            }
        ]
    )
    write_csv_df(df_sum, OUT_DIR / "summary.csv")

    # 6. Export lowest consistency & largest QE drop Top 15
    write_csv_df(df_g4.sort_values("chrf_pp_consistency", ascending=True).head(top_k), OUT_DIR / "lowest15_chrf_consistency.csv")
    write_csv_df(df_g4.sort_values("bertscore_f1_consistency", ascending=True).head(top_k), OUT_DIR / "lowest15_bertscore_consistency.csv")
    if qe_noisy is not None:
        write_csv_df(df_g4.sort_values("cometkiwi_noisy_qe", ascending=True).head(top_k), OUT_DIR / "lowest15_cometkiwi_noisy_qe.csv")
        write_csv_df(df_g4.sort_values("cometkiwi_delta", ascending=True).head(top_k), OUT_DIR / "largest15_cometkiwi_noise_drop.csv")

    # 7. Save G4 audit & runtime snapshot
    audit_payload = {
        "audit": audit_info,
        "runtime": collect_runtime_snapshot(cfg, bert_meta, comet_meta),
    }
    write_json(audit_payload, OUT_DIR / "audit.json")

    qe_str = (
        f" | CometKiwi QE: noisy={qn_stats['mean']:.4f}, clean={qc_stats['mean']:.4f}, delta={qd_stats['mean']:+.4f}"
        if qe_noisy is not None
        else " | CometKiwi QE=skipped"
    )
    print(
        f"  [{GROUP_KEY} summary] n={len(df_g4)} | exact_match={exact_cnt} | "
        f"chrF++ cons={chrf_stats['mean']:.4f} (±{chrf_stats['std']:.4f}) | "
        f"BERTScore cons={bs_stats['mean']:.6f} (±{bs_stats['std']:.6f}){qe_str}"
    )


if __name__ == "__main__":
    main()
