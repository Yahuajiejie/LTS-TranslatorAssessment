#!/usr/bin/env python3
"""
Human Evaluation Analyzer & Chart Generator
===========================================
Run AFTER all 3 teammates complete `./experiment/quality/aggregate/human_eval_100_3raters.xlsx`.

Outputs (saved in `./experiment/quality/aggregate/`):
  - human_eval_group_summary.csv
  - human_eval_inter_rater_agreement.csv
  - human_eval_fluent_inadequate_rate.csv  (reports numerator, denominator, ratio; labeled exploratory)
  - figures/fig2_human_adequacy_fluency.png
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

STEP3_DIR = Path(__file__).resolve().parents[1]
if str(STEP3_DIR) not in sys.path:
    sys.path.insert(0, str(STEP3_DIR))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.io_utils import EXPERIMENT_DIR, QUALITY_DIR, load_config, write_csv_df

matplotlib.use("Agg")

AGG_DIR = QUALITY_DIR / "aggregate"
FIG_DIR = AGG_DIR / "figures"
DEFAULT_XLSX = AGG_DIR / "human_eval_100_3raters.xlsx"


def validate_score_series(s: pd.Series, col_name: str) -> pd.Series:
    numeric = pd.to_numeric(s, errors="coerce")
    invalid = numeric.dropna()[~numeric.dropna().isin([1, 2, 3, 4, 5])]
    if len(invalid) > 0:
        raise ValueError(f"Column {col_name} contains invalid scores (must be 1–5): {invalid.tolist()}")
    return numeric


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed 3-rater human evaluation workbook.")
    parser.add_argument("--input", type=Path, default=DEFAULT_XLSX)
    args = parser.parse_args()

    cfg = load_config()
    if not args.input.exists():
        raise FileNotFoundError(f"Workbook not found: {args.input}")

    df = pd.read_excel(args.input, sheet_name="Evaluation_Sheet")
    raters = [("R1", "R1_Adequacy", "R1_Fluency"), ("R2", "R2_Adequacy", "R2_Fluency"), ("R3", "R3_Adequacy", "R3_Fluency")]
    for _, acol, fcol in raters:
        df[acol] = validate_score_series(df[acol], acol)
        df[fcol] = validate_score_series(df[fcol], fcol)

    total_rated = sum(int((df[a].notna() & df[f].notna()).sum()) for _, a, f in raters)
    if total_rated == 0:
        print("[notice] No human ratings found in Evaluation_Sheet yet. Fill in R1/R2/R3 Adequacy & Fluency (1–5) and re-run.")
        return

    groups = ["G0", "G1", "G2", "G3", "G4"]
    summary_rows = []
    for g in groups:
        sub = df[df["group"] == g]
        adeq_all = pd.concat([sub[a] for _, a, _ in raters]).dropna()
        flu_all = pd.concat([sub[f] for _, _, f in raters]).dropna()
        row = {
            "group": g,
            "group_label": cfg["groups"][g]["label"],
            "n_sentences": len(sub),
            "n_valid_ratings_adeq": len(adeq_all),
            "n_valid_ratings_flu": len(flu_all),
            "adequacy_mean": round(float(adeq_all.mean()), 4) if len(adeq_all) else np.nan,
            "adequacy_std": round(float(adeq_all.std(ddof=1)), 4) if len(adeq_all) > 1 else np.nan,
            "fluency_mean": round(float(flu_all.mean()), 4) if len(flu_all) else np.nan,
            "fluency_std": round(float(flu_all.std(ddof=1)), 4) if len(flu_all) > 1 else np.nan,
        }
        for rname, a, f in raters:
            row[f"{rname}_adeq_mean"] = round(float(sub[a].mean()), 4) if sub[a].notna().any() else np.nan
            row[f"{rname}_flu_mean"] = round(float(sub[f].mean()), 4) if sub[f].notna().any() else np.nan
        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    write_csv_df(df_sum, AGG_DIR / "human_eval_group_summary.csv")

    agree_rows = []
    for dim, col_idx in [("Adequacy", 1), ("Fluency", 2)]:
        for rA, rB in combinations(raters, 2):
            pair = df[[rA[col_idx], rB[col_idx]]].dropna()
            if len(pair) < 2:
                continue
            a_vals = pair.iloc[:, 0].to_numpy()
            b_vals = pair.iloc[:, 1].to_numpy()
            rho, pval = spearmanr(a_vals, b_vals)
            diff = np.abs(a_vals - b_vals)
            agree_rows.append(
                {
                    "dimension": dim,
                    "rater_pair": f"{rA[0]} vs {rB[0]}",
                    "n_overlap": len(pair),
                    "spearman_rho": round(float(rho), 4) if not np.isnan(rho) else np.nan,
                    "p_value": round(float(pval), 6) if not np.isnan(pval) else np.nan,
                    "mean_abs_diff": round(float(diff.mean()), 4),
                    "exact_agreement_rate": round(float((diff == 0).mean()), 4),
                    "within_1_agreement_rate": round(float((diff <= 1).mean()), 4),
                }
            )
    write_csv_df(pd.DataFrame(agree_rows), AGG_DIR / "human_eval_inter_rater_agreement.csv")

    adeq_max = cfg["exploratory_fluent_inadequate"]["adequacy_max"]
    flu_min = cfg["exploratory_fluent_inadequate"]["fluency_min"]
    fi_rows = []
    for scope_name, sub_df in [("ALL (G0–G4)", df)] + [(g, df[df["group"] == g]) for g in groups]:
        num_total = 0
        den_total = 0
        for rname, a, f in raters:
            valid = sub_df[[a, f]].dropna()
            den = len(valid)
            num = int(((valid[a] <= adeq_max) & (valid[f] >= flu_min)).sum())
            num_total += num
            den_total += den
            if scope_name == "ALL (G0–G4)":
                fi_rows.append(
                    {
                        "scope": f"{scope_name} — {rname}",
                        "numerator_fluent_inadequate": num,
                        "denominator_valid_rated": den,
                        "rate": round(num / den, 4) if den > 0 else np.nan,
                        "status": "Exploratory indicator (Adequacy<=2 & Fluency>=4; not standardized)",
                    }
                )
        fi_rows.append(
            {
                "scope": f"{scope_name} — Pooled (3 Raters)",
                "numerator_fluent_inadequate": num_total,
                "denominator_valid_rated": den_total,
                "rate": round(num_total / den_total, 4) if den_total > 0 else np.nan,
                "status": "Exploratory indicator (Adequacy<=2 & Fluency>=4; not standardized)",
            }
        )
    write_csv_df(pd.DataFrame(fi_rows), AGG_DIR / "human_eval_fluent_inadequate_rate.csv")

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    x = np.arange(len(groups))
    w = 0.35
    a_means = df_sum["adequacy_mean"].fillna(0).to_numpy()
    a_stds = df_sum["adequacy_std"].fillna(0).to_numpy()
    f_means = df_sum["fluency_mean"].fillna(0).to_numpy()
    f_stds = df_sum["fluency_std"].fillna(0).to_numpy()

    b1 = ax.bar(x - w / 2, a_means, yerr=a_stds, width=w, capsize=4, label="Adequacy (1–5)", color="#2563EB", alpha=0.88, edgecolor="#1F2937")
    b2 = ax.bar(x + w / 2, f_means, yerr=f_stds, width=w, capsize=4, label="Fluency (1–5)", color="#10B981", alpha=0.88, edgecolor="#1F2937")

    ax.set_xticks(x)
    ax.set_xticklabels([cfg["groups"][g]["short_label"] for g in groups], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Human Rating (1–5 Scale)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 5.7)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_title("Human Evaluation of Google Translate (En → Zh): Adequacy vs. Fluency (3 Raters)", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=10, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars, ms in [(b1, a_means), (b2, f_means)]:
        for bar, m in zip(bars, ms):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 0.12, f"{m:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.text(
        0.5, 0.01,
        "Note: 20 stratified sentences per group (100 total), scored independently by 3 raters. G4 Adequacy rated directly against source_en + source_en_clean.",
        ha="center", fontsize=8.5, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_fig = FIG_DIR / "fig2_human_adequacy_fluency.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_fig.relative_to(EXPERIMENT_DIR.parent)}")


if __name__ == "__main__":
    main()
