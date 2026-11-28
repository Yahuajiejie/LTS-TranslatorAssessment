#!/usr/bin/env python3
"""
Human Evaluation Analyzer & Chart Generator (3 Dimensions x 3 Raters)
=====================================================================
Run AFTER all 3 teammates complete `./experiment/quality/aggregate/human_eval_100_3raters.xlsx`.

Dimensions:
  1. Adequacy (1-5)
  2. Fluency (1-5)
  3. Pragmatic Appropriateness (1-5)

Outputs (saved in `./experiment/quality/aggregate/`):
  - human_eval_group_summary.csv
  - human_eval_inter_rater_agreement.csv
  - human_eval_fluent_inadequate_rate.csv  (numerator, denominator, ratio; labeled exploratory)
  - human_eval_stat_welch_anova.csv        (4-step stats on G0-G3 sentence-mean human ratings)
  - human_eval_stat_games_howell.csv       (Games-Howell + Hedges' g + 95% CI on G0-G3)
  - figures/fig2_human_adequacy_fluency_pragmatic.png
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
from common.stats_utils import games_howell_with_effect_sizes, welch_oneway_anova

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
    parser = argparse.ArgumentParser(description="Analyze completed 3-rater, 3-dimension human evaluation workbook.")
    parser.add_argument("--input", type=Path, default=DEFAULT_XLSX)
    args = parser.parse_args()

    cfg = load_config()
    if not args.input.exists():
        raise FileNotFoundError(f"Workbook not found: {args.input}")

    df = pd.read_excel(args.input, sheet_name="Evaluation_Sheet")
    raters = [
        ("R1", "R1_Adequacy", "R1_Fluency", "R1_Pragmatic"),
        ("R2", "R2_Adequacy", "R2_Fluency", "R2_Pragmatic"),
        ("R3", "R3_Adequacy", "R3_Fluency", "R3_Pragmatic"),
    ]
    for _, acol, fcol, pcol in raters:
        df[acol] = validate_score_series(df[acol], acol)
        df[fcol] = validate_score_series(df[fcol], fcol)
        df[pcol] = validate_score_series(df[pcol], pcol)

    total_rated = sum(int((df[a].notna() & df[f].notna()).sum()) for _, a, f, _ in raters)
    if total_rated == 0:
        print("[notice] No human ratings found in Evaluation_Sheet yet. Fill in R1/R2/R3 scores (1–5) and re-run.")
        return

    # Sentence-level consensus means (across raters) for G0-G3 statistical testing
    df["sent_adequacy"] = df[[a for _, a, _, _ in raters]].mean(axis=1)
    df["sent_fluency"] = df[[f for _, _, f, _ in raters]].mean(axis=1)
    df["sent_pragmatic"] = df[[p for _, _, _, p in raters]].mean(axis=1)

    groups = ["G0", "G1", "G2", "G3", "G4"]
    summary_rows = []
    for g in groups:
        sub = df[df["group"] == g]
        adeq_all = pd.concat([sub[a] for _, a, _, _ in raters]).dropna()
        flu_all = pd.concat([sub[f] for _, _, f, _ in raters]).dropna()
        prag_all = pd.concat([sub[p] for _, _, _, p in raters]).dropna()

        def _iqr(s: pd.Series) -> float:
            return round(float(np.percentile(s, 75) - np.percentile(s, 25)), 4) if len(s) else np.nan

        row = {
            "group": g,
            "group_label": cfg["groups"][g]["label"],
            "n_sentences": len(sub),
            "adequacy_mean": round(float(adeq_all.mean()), 4) if len(adeq_all) else np.nan,
            "adequacy_std": round(float(adeq_all.std(ddof=1)), 4) if len(adeq_all) > 1 else np.nan,
            "adequacy_median": round(float(adeq_all.median()), 4) if len(adeq_all) else np.nan,
            "adequacy_iqr": _iqr(adeq_all),
            "fluency_mean": round(float(flu_all.mean()), 4) if len(flu_all) else np.nan,
            "fluency_std": round(float(flu_all.std(ddof=1)), 4) if len(flu_all) > 1 else np.nan,
            "fluency_median": round(float(flu_all.median()), 4) if len(flu_all) else np.nan,
            "fluency_iqr": _iqr(flu_all),
            "pragmatic_mean": round(float(prag_all.mean()), 4) if len(prag_all) else np.nan,
            "pragmatic_std": round(float(prag_all.std(ddof=1)), 4) if len(prag_all) > 1 else np.nan,
            "pragmatic_median": round(float(prag_all.median()), 4) if len(prag_all) else np.nan,
            "pragmatic_iqr": _iqr(prag_all),
        }
        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    write_csv_df(df_sum, AGG_DIR / "human_eval_group_summary.csv")

    # Inter-rater agreement across all 3 dimensions
    agree_rows = []
    for dim, col_idx in [("Adequacy", 1), ("Fluency", 2), ("Pragmatic_Appropriateness", 3)]:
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

    # Exploratory Fluent but Inadequate Translation Rate
    adeq_max = cfg["exploratory_fluent_inadequate"]["adequacy_max"]
    flu_min = cfg["exploratory_fluent_inadequate"]["fluency_min"]
    fi_rows = []
    for scope_name, sub_df in [("ALL (G0–G4)", df)] + [(g, df[df["group"] == g]) for g in groups]:
        num_total = 0
        den_total = 0
        for rname, a, f, _ in raters:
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

    # 4-Step statistical tests on G0-G3 sentence-level human ratings
    df_g03 = df[df["group"].isin(["G0", "G1", "G2", "G3"])].copy()
    alpha = float(cfg["stats"]["alpha"])
    n_boot = int(cfg["stats"]["n_bootstrap"])
    seed = int(cfg["random_seed"])
    w_rows, gh_rows = [], []
    for col, label in [
        ("sent_adequacy", "Human Adequacy"),
        ("sent_fluency", "Human Fluency"),
        ("sent_pragmatic", "Human Pragmatic Appropriateness"),
    ]:
        if all(df_g03.loc[df_g03["group"] == g, col].notna().sum() >= 3 for g in ["G0", "G1", "G2", "G3"]):
            wres = welch_oneway_anova(df_g03, "group", col, ["G0", "G1", "G2", "G3"], label, alpha=alpha, n_bootstrap=n_boot, seed=seed)
            w_rows.append(wres)
            if wres["significant"]:
                gh_rows.extend(games_howell_with_effect_sizes(df_g03, "group", col, ["G0", "G1", "G2", "G3"], label, alpha=alpha, n_bootstrap=n_boot, seed=seed))
    if w_rows:
        write_csv_df(pd.DataFrame(w_rows), AGG_DIR / "human_eval_stat_welch_anova.csv")
    if gh_rows:
        write_csv_df(pd.DataFrame(gh_rows), AGG_DIR / "human_eval_stat_games_howell.csv")

    # 3-Bar Chart: Adequacy, Fluency, Pragmatic Appropriateness
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    x = np.arange(len(groups))
    w = 0.25
    a_m, a_s = df_sum["adequacy_mean"].fillna(0).to_numpy(), df_sum["adequacy_std"].fillna(0).to_numpy()
    f_m, f_s = df_sum["fluency_mean"].fillna(0).to_numpy(), df_sum["fluency_std"].fillna(0).to_numpy()
    p_m, p_s = df_sum["pragmatic_mean"].fillna(0).to_numpy(), df_sum["pragmatic_std"].fillna(0).to_numpy()

    b1 = ax.bar(x - w, a_m, yerr=a_s, width=w, capsize=3.5, label="Adequacy (1–5)", color="#2563EB", alpha=0.88, edgecolor="#1F2937")
    b2 = ax.bar(x, f_m, yerr=f_s, width=w, capsize=3.5, label="Fluency (1–5)", color="#10B981", alpha=0.88, edgecolor="#1F2937")
    b3 = ax.bar(x + w, p_m, yerr=p_s, width=w, capsize=3.5, label="Pragmatic Appropriateness (1–5)", color="#F59E0B", alpha=0.88, edgecolor="#1F2937")

    ax.set_xticks(x)
    ax.set_xticklabels([cfg["groups"][g]["short_label"] for g in groups], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Human Rating (1–5 Scale)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 5.8)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_title("Human Evaluation of Google Translate (En → Zh): Adequacy, Fluency & Pragmatic Appropriateness", fontsize=12, fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars, ms in [(b1, a_m), (b2, f_m), (b3, p_m)]:
        for bar, m in zip(bars, ms):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 0.10, f"{m:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.text(
        0.5, 0.01,
        "Note: 20 stratified sentences per group (100 total), scored independently by 3 raters. G4 judged directly against erroneous & corrected English inputs.",
        ha="center", fontsize=8.5, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_fig = FIG_DIR / "fig2_human_adequacy_fluency_pragmatic.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_fig.relative_to(EXPERIMENT_DIR.parent)}")


if __name__ == "__main__":
    main()
