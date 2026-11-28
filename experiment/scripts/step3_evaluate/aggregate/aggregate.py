#!/usr/bin/env python3
"""
Step 3 Cross-Group Aggregation, 4-Step Statistical Analysis & Visualization
===========================================================================
- STRICT RULE: Reads ONLY pre-computed per-group outputs from `./experiment/quality/G0..G4/`.
  NEVER recomputes chrF++, BERTScore-F1, or COMET!
- Outputs everything to `./experiment/quality/aggregate/`:
    * Cross-group summaries & global Lowest-15 exports (chrF++, BERTScore-F1, COMET-DA)
    * 4-Step Statistical Analysis for G0-G3 (per metric independently; NEVER mixes G4):
        - stat_descriptives.csv                (Step 1: Mean, SD, Median, IQR, 95% CI, Shapiro-Wilk)
        - stat_welch_anova.csv                 (Step 2 + Step 4 Omnibus: Welch F, df1, df2, p, ω² + 95% CI, Levene, Kruskal-Wallis)
        - stat_games_howell_effect_sizes.csv   (Step 3 + Step 4 Pairwise: Games-Howell p_adj, ΔMean 95% CI, Hedges' g + 95% CI)
        - stat_g4_cometkiwi_paired.csv         (G4 Paired QE stats when CometKiwi is computed)
        - statistical_report.md                (Readable summary report of all statistical tests)
    * data_quality_report.md & eval_config_snapshot.json
    * Publication-grade figures:
        - figures/fig1_g0_g3_auto_metrics.png  (2-panel or 3-panel with COMET-DA)
        - figures/fig1b_g4_noise_consistency.png (2-panel consistency, or 3-panel with CometKiwi QE)
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

STEP3_DIR = Path(__file__).resolve().parents[1]
if str(STEP3_DIR) not in sys.path:
    sys.path.insert(0, str(STEP3_DIR))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.io_utils import (
    EXPERIMENT_DIR,
    QUALITY_DIR,
    RESULTS_DIR,
    load_config,
    read_csv_rows,
    read_json,
    write_csv_df,
    write_json,
)
from common.stats_utils import (
    compute_descriptives,
    games_howell_with_effect_sizes,
    paired_comparison_stats,
    welch_oneway_anova,
)

matplotlib.use("Agg")

AGG_DIR = QUALITY_DIR / "aggregate"
FIG_DIR = AGG_DIR / "figures"


def require_file(path: Path, group_hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing pre-computed file: {path}\n"
            f"Please run `{group_hint}/evaluate.py` first before running aggregate.py."
        )
    return path


def build_global_audit_report(cfg: dict[str, Any], audits: dict[str, dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Step 3 Data Quality Audit Report (Aggregated from G0–G4)",
        "",
        f"- **Generated at**: `{datetime.now().isoformat(timespec='seconds')}`",
        "- **Source**: Aggregated directly from per-group `audit.json` files (zero metric recomputation).",
        "- **Policy**: Zero rows were silently dropped; raw files in `./experiment/results/` were never modified.",
        "",
        "## 1. Main Experimental Groups (G0–G4)",
        "",
        "| Group | File | Rows | Duplicate IDs | Empty Critical Cells | Non-ZH Output | `ref_cn` CJK-Space Rows | `ref_cn` Traditional-Char Rows |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    details: list[str] = []
    for gkey in ["G0", "G1", "G2", "G3", "G4"]:
        a = audits[gkey]["audit"]
        if gkey != "G4":
            space_str = str(a["ref_cn_cjk_space_count"])
            trad_str = str(a["ref_cn_traditional_char_count"])
            if a["ref_cn_traditional_char_ids"]:
                details.append(
                    f"- **{gkey}** Traditional-character `ref_cn` IDs ({len(a['ref_cn_traditional_char_ids'])}): "
                    f"`{', '.join(a['ref_cn_traditional_char_ids'])}`."
                )
        else:
            space_str = "N/A"
            trad_str = "N/A"
            details.append(
                f"- **G4 (Paired Check)**: `source_en == source_en_clean`: **{a['identical_en_pairs']}**; "
                f"byte-identical `google_zh == google_clean_zh`: **{a['exact_identical_zh_outputs']} / {a['rows']}**."
            )

        lines.append(
            f"| {gkey} | `{a['file']}` | {a['rows']} | {a['duplicate_ids']} | "
            f"{a['empty_critical_cells']} | {a['non_zh_outputs']} | {space_str} | {trad_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Normalization & Supplemental Files Disclosure",
            "",
            "- **In-memory CJK whitespace normalization for `chrF++`**: Directly deletes whitespace between adjacent Chinese characters "
            "`(?<=[\\u4e00-\\u9fff])\\s+(?=[\\u4e00-\\u9fff]) -> ''` in memory before `chrF++` scoring without altering raw CSV files. "
            "`bert-base-chinese` and `COMET` operate on subword tokens and are not affected by CJK spaces.",
        ]
    )
    lines.extend(details)

    for supp in cfg.get("supplemental_files_excluded_from_main_eval", []):
        sp = RESULTS_DIR / supp
        if sp.exists():
            _, srows = read_csv_rows(sp)
            lines.append(
                f"- **Supplemental file excluded from G0–G4 main evaluation & 100-row human sample**: `{supp}` "
                f"({len(srows)} rows, monolingual Reddit EN source from MTNT without `ref_cn`)."
            )

    out_path = AGG_DIR / "data_quality_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def write_statistical_report_md(
    df_desc: pd.DataFrame,
    df_welch: pd.DataFrame,
    df_gh: pd.DataFrame,
    g4_qe_stats: dict[str, Any] | None,
) -> None:
    lines: list[str] = [
        "# Step 3 Statistical Significance Analysis Report (G0–G3)",
        "",
        f"- **Generated at**: `{datetime.now().isoformat(timespec='seconds')}`",
        "- **Pipeline**: Step 1 Descriptive Statistics (Mean, SD, Median, IQR, 95% CI) → "
        "Step 2 Welch's One-Way ANOVA (+ Levene & Kruskal–Wallis diagnostics) → "
        "Step 3 Games–Howell Post-Hoc Pairwise Comparisons → "
        "Step 4 Effect Sizes (Welch ω² & Hedges' g) + 95% Bootstrap CIs.",
        "- **Scope**: Strictly compares G0–G3 (reference-based metrics). G4 is analyzed separately.",
        "",
        "## Step 1. Descriptive Statistics",
        "",
        "| Metric | Group | $n$ | Mean ± SD | 95% CI (Mean) | Median (IQR) | [Min, Max] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_desc.iterrows():
        lines.append(
            f"| {r['metric']} | {r['group']} | {int(r['n'])} | "
            f"{r['mean']:.4f} ± {r['sd']:.4f} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | "
            f"{r['median']:.4f} ({r['iqr']:.4f}) | [{r['min']:.4f}, {r['max']:.4f}] |"
        )

    lines.extend(
        [
            "",
            "## Step 2. Welch's One-Way ANOVA & Omnibus Effect Size (ω²)",
            "",
            "| Metric | Levene $p$ | Welch $F$ ($df_1$, $df_2$) | Welch $p$ | Sig. | Welch $\\omega^2$ [95% CI] | Kruskal–Wallis $H$ ($p$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    def _fmt_p(p: float) -> str:
        if p == 0.0 or p < 1e-16:
            return "< 1e-16"
        if p < 1e-4:
            return f"{p:.3e}"
        return f"{p:.4f}"

    for _, r in df_welch.iterrows():
        lines.append(
            f"| {r['metric']} | {r['levene_p']:.4g} | "
            f"{r['welch_f']:.2f} ({int(r['df1'])}, {r['df2']:.1f}) | {_fmt_p(float(r['welch_p']))} | `{r['sig_stars']}` | "
            f"{r['omega_sq_welch']:.4f} [{r['omega_sq_ci95_low']:.4f}, {r['omega_sq_ci95_high']:.4f}] | "
            f"{r['kruskal_h']:.2f} ({_fmt_p(float(r['kruskal_p']))}) |"
        )

    lines.extend(
        [
            "",
            "## Step 3 & Step 4. Games–Howell Post-Hoc & Pairwise Effect Sizes (Hedges' g)",
            "",
            "| Metric | Comparison | ΔMean (A − B) [95% CI] | $t$ ($df$) | $p_{\\text{adj}}$ | Sig. | Hedges' $g$ [95% CI] | Magnitude |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in df_gh.iterrows():
        lines.append(
            f"| {r['metric']} | {r['group_A']} vs {r['group_B']} | "
            f"{r['mean_diff']:+.4f} [{r['ci95_diff_low']:+.4f}, {r['ci95_diff_high']:+.4f}] | "
            f"{r['t_stat']:.2f} ({r['df_welch']:.1f}) | {_fmt_p(float(r['p_adj_gh']))} | `{r['sig_stars']}` | "
            f"{r['hedges_g']:+.4f} [{r['hedges_g_ci95_low']:+.4f}, {r['hedges_g_ci95_high']:+.4f}] | {r['effect_magnitude']} |"
        )

    if g4_qe_stats and g4_qe_stats.get("n_pairs", 0) >= 3:
        lines.extend(
            [
                "",
                "## G4 Independent Paired QE Analysis (CometKiwi: Erroneous Input vs. Corrected Input)",
                "",
                f"- **Pairs ($n$)**: {g4_qe_stats['n_pairs']}",
                f"- **Noisy Input Translation QE**: Mean = {g4_qe_stats['noisy_mean']:.4f} ± {g4_qe_stats['noisy_sd']:.4f} "
                f"(Median = {g4_qe_stats['noisy_median']:.4f}, IQR = {g4_qe_stats['noisy_iqr']:.4f})",
                f"- **Clean Input Translation QE**: Mean = {g4_qe_stats['clean_mean']:.4f} ± {g4_qe_stats['clean_sd']:.4f} "
                f"(Median = {g4_qe_stats['clean_median']:.4f}, IQR = {g4_qe_stats['clean_iqr']:.4f})",
                f"- **Quality Change (Noisy − Clean)**: {g4_qe_stats['mean_diff_noisy_minus_clean']:+.4f} "
                f"[95% CI: {g4_qe_stats['ci95_diff_low']:+.4f}, {g4_qe_stats['ci95_diff_high']:+.4f}]",
                f"- **Paired $t$-test**: $t = {g4_qe_stats['paired_t']:.3f}$, $p = {g4_qe_stats['paired_t_p']}$ (**{g4_qe_stats['sig_stars']}**); "
                f"Wilcoxon $p = {g4_qe_stats['wilcoxon_p']}$",
                f"- **Paired Hedges' $g_z$**: {g4_qe_stats['hedges_gz']:+.4f} "
                f"[95% CI: {g4_qe_stats['hedges_gz_ci95_low']:+.4f}, {g4_qe_stats['hedges_gz_ci95_high']:+.4f}] ({g4_qe_stats['effect_magnitude']})",
            ]
        )

    out_path = AGG_DIR / "statistical_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def plot_part_a_figure(cfg: dict[str, Any], df_sum: pd.DataFrame, has_comet: bool) -> None:
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.edgecolor": "#374151", "axes.linewidth": 0.9}
    )
    groups = ["G0", "G1", "G2", "G3"]
    labels = [cfg["groups"][g]["short_label"] for g in groups]
    colors = ["#2563EB", "#0D9488", "#D97706", "#E11D48"]
    x = np.arange(len(groups))

    panels = [
        ("chrf_pp", "chrF++ Score (0–100)", "A. Surface Overlap (chrF++)", "{:.1f}\n(±{:.1f})", 0.0, None),
        ("bertscore_f1", "BERTScore-F1 (bert-base-chinese)", "B. Semantic Similarity (BERTScore-F1)", "{:.3f}\n(±{:.3f})", None, 1.05),
    ]
    if has_comet:
        panels.append(
            ("comet_da", "COMET-DA Score (wmt22-comet-da)", "C. Neural MT Quality (COMET-DA)", "{:.3f}\n(±{:.3f})", None, 1.05)
        )

    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.8), dpi=300)
    if len(panels) == 1:
        axes = [axes]

    for ax, (mcol, ylabel, title, fmt, ylo, yhi) in zip(axes, panels):
        means = [float(df_sum.loc[df_sum["group"] == g, f"{mcol}_mean"].iloc[0]) for g in groups]
        stds = [float(df_sum.loc[df_sum["group"] == g, f"{mcol}_std"].iloc[0]) for g in groups]
        bars = ax.bar(
            x, means, yerr=stds, capsize=5, width=0.56, color=colors, alpha=0.88,
            edgecolor="#1F2937", linewidth=0.8, error_kw={"elinewidth": 1.2, "ecolor": "#1F2937"},
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        low_bound = ylo if ylo is not None else max(0.0, min(m - s for m, s in zip(means, stds)) - 0.12)
        high_bound = yhi if yhi is not None else max(m + s for m, s in zip(means, stds)) + 14.0
        ax.set_ylim(low_bound, high_bound)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        offset = 1.8 if mcol == "chrf_pp" else 0.015
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(m + s + offset, high_bound - 0.06 * (high_bound - low_bound)),
                fmt.format(m, s),
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#111827",
            )

    fig.suptitle(
        "Google Translate (En → Zh) Reference-Based Automatic Evaluation Across G0–G3 (n = 100 / group)",
        fontsize=12.8, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Note: Automatic metrics measure translation similarity/quality against human Chinese references and are distinct from human Adequacy/Fluency/Pragmatic ratings. G4 is evaluated separately.",
        ha="center", fontsize=8.4, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path = FIG_DIR / "fig1_g0_g3_auto_metrics.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def plot_part_b_figure(df_g4: pd.DataFrame, df_g4_sum: pd.DataFrame, has_qe: bool) -> None:
    ncols = 3 if has_qe else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.3 * ncols, 4.4), dpi=300)

    ax = axes[0]
    m = float(df_g4_sum["chrf_pp_consistency_mean"].iloc[0])
    s = float(df_g4_sum["chrf_pp_consistency_std"].iloc[0])
    ax.hist(df_g4["chrf_pp_consistency"], bins=16, color="#6366F1", alpha=0.82, edgecolor="#1F2937", linewidth=0.7)
    ax.axvline(m, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean = {m:.1f} (±{s:.1f})")
    ax.set_xlabel("chrF++ Consistency (Noisy vs. Corrected Input)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Number of Sentence Pairs", fontsize=9.8, fontweight="bold")
    ax.set_title("A. Surface Output Consistency", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    bm = float(df_g4_sum["bertscore_f1_consistency_mean"].iloc[0])
    bs = float(df_g4_sum["bertscore_f1_consistency_std"].iloc[0])
    ax.hist(df_g4["bertscore_f1_consistency"], bins=16, color="#0EA5E9", alpha=0.82, edgecolor="#1F2937", linewidth=0.7)
    ax.axvline(bm, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean = {bm:.3f} (±{bs:.3f})")
    ax.set_xlabel("BERTScore-F1 Consistency (bert-base-chinese)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Number of Sentence Pairs", fontsize=9.8, fontweight="bold")
    ax.set_title("B. Semantic Output Consistency", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if has_qe:
        ax = axes[2]
        qn = df_g4["cometkiwi_noisy_qe"].dropna()
        qc = df_g4["cometkiwi_clean_qe"].dropna()
        ax.hist(qc, bins=16, color="#10B981", alpha=0.55, edgecolor="#1F2937", linewidth=0.6, label=f"Clean Input ({qc.mean():.3f})")
        ax.hist(qn, bins=16, color="#F59E0B", alpha=0.60, edgecolor="#1F2937", linewidth=0.6, label=f"Noisy Input ({qn.mean():.3f})")
        ax.set_xlabel("CometKiwi QE Score (wmt22-cometkiwi-da)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Number of Sentence Pairs", fontsize=9.8, fontweight="bold")
        ax.set_title("C. Reference-Free QE (Noisy vs. Clean)", fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    exact_cnt = int(df_g4_sum["exact_output_match_count"].iloc[0])
    fig.suptitle(
        f"G4 (Noisy / JFLEG) Output Consistency & QE Distribution (n = 100 pairs; {exact_cnt} exact output matches)",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Caution: Panels A–B measure output stability under noise (NOT translation correctness). Panel C (if computed) estimates quality relative to clean source meaning.",
        ha="center", fontsize=8.4, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    out_path = FIG_DIR / "fig1b_g4_noise_consistency.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def main() -> None:
    print("=== [Aggregate] Reading pre-computed G0–G4 outputs & Running 4-Step Statistical Analysis ===")
    cfg = load_config()
    top_k = int(cfg["top_k_lowest"])
    alpha = float(cfg["stats"]["alpha"])
    n_boot = int(cfg["stats"]["n_bootstrap"])
    seed = int(cfg["random_seed"])
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Read G0-G3 pre-computed outputs
    part_a_summaries: list[pd.DataFrame] = []
    part_a_sentences: list[pd.DataFrame] = []
    audits: dict[str, dict[str, Any]] = {}

    for gkey in ["G0", "G1", "G2", "G3"]:
        gdir = QUALITY_DIR / gkey
        sum_df = pd.read_csv(require_file(gdir / "summary.csv", gkey), encoding="utf-8-sig")
        sent_df = pd.read_csv(require_file(gdir / "sentence_scores.csv", gkey), encoding="utf-8-sig")
        audits[gkey] = read_json(require_file(gdir / "audit.json", gkey))

        if "idiom" in sent_df.columns:
            sent_df["linguistic_tag"] = sent_df["idiom"]
        elif "domain" in sent_df.columns:
            sent_df["linguistic_tag"] = sent_df["domain"]
        else:
            sent_df["linguistic_tag"] = ""

        if "comet_da" not in sent_df.columns:
            sent_df["comet_da"] = np.nan

        part_a_summaries.append(sum_df)
        part_a_sentences.append(
            sent_df[
                [
                    "group", "group_label", "id", "source_en", "ref_cn", "google_zh",
                    "linguistic_tag", "word_count", "chrf_pp", "bertscore_f1", "comet_da",
                ]
            ]
        )

    df_part_a_sum = pd.concat(part_a_summaries, ignore_index=True)
    df_part_a_all = pd.concat(part_a_sentences, ignore_index=True)
    has_comet_da = bool(df_part_a_all["comet_da"].notna().all())

    write_csv_df(df_part_a_sum, AGG_DIR / "part_a_g0_g3_group_summary.csv")
    write_csv_df(df_part_a_all, AGG_DIR / "part_a_g0_g3_all_sentence_scores.csv")

    export_cols = [
        "group", "id", "source_en", "ref_cn", "google_zh",
        "linguistic_tag", "chrf_pp", "bertscore_f1", "comet_da",
    ]
    write_csv_df(
        df_part_a_all.sort_values("chrf_pp", ascending=True).head(top_k)[export_cols],
        AGG_DIR / "part_a_lowest15_chrf_global.csv",
    )
    write_csv_df(
        df_part_a_all.sort_values("bertscore_f1", ascending=True).head(top_k)[export_cols],
        AGG_DIR / "part_a_lowest15_bertscore_global.csv",
    )
    if has_comet_da:
        write_csv_df(
            df_part_a_all.sort_values("comet_da", ascending=True).head(top_k)[export_cols],
            AGG_DIR / "part_a_lowest15_comet_global.csv",
        )

    # 2. Read G4 pre-computed outputs (strictly separate from G0-G3)
    g4_dir = QUALITY_DIR / "G4"
    df_g4_sum = pd.read_csv(require_file(g4_dir / "summary.csv", "G4"), encoding="utf-8-sig")
    df_g4_sent = pd.read_csv(require_file(g4_dir / "consistency_scores.csv", "G4"), encoding="utf-8-sig")
    audits["G4"] = read_json(require_file(g4_dir / "audit.json", "G4"))
    write_csv_df(df_g4_sum, AGG_DIR / "part_b_g4_summary.csv")

    has_g4_qe = (
        "cometkiwi_noisy_qe" in df_g4_sent.columns
        and "cometkiwi_clean_qe" in df_g4_sent.columns
        and bool(df_g4_sent["cometkiwi_noisy_qe"].notna().all())
    )

    # 3. Run 4-Step Statistical Significance Analysis on G0-G3 (each metric independently!)
    metrics_to_test = [
        ("chrf_pp", "chrF++"),
        ("bertscore_f1", "BERTScore-F1"),
    ]
    if has_comet_da:
        metrics_to_test.append(("comet_da", "COMET-DA (wmt22-comet-da)"))

    group_order = ["G0", "G1", "G2", "G3"]
    all_desc: list[dict[str, Any]] = []
    all_welch: list[dict[str, Any]] = []
    all_gh: list[dict[str, Any]] = []

    for mcol, mlabel in metrics_to_test:
        print(f"  [stats] Running 4-step statistical analysis for {mlabel} ...")
        all_desc.extend(compute_descriptives(df_part_a_all, "group", mcol, group_order, mlabel))
        welch_res = welch_oneway_anova(
            df_part_a_all, "group", mcol, group_order, mlabel,
            alpha=alpha, n_bootstrap=n_boot, seed=seed,
        )
        all_welch.append(welch_res)
        if welch_res["significant"]:
            all_gh.extend(
                games_howell_with_effect_sizes(
                    df_part_a_all, "group", mcol, group_order, mlabel,
                    alpha=alpha, n_bootstrap=n_boot, seed=seed,
                )
            )

    df_desc = pd.DataFrame(all_desc)
    df_welch = pd.DataFrame(all_welch)
    df_gh = pd.DataFrame(all_gh)
    write_csv_df(df_desc, AGG_DIR / "stat_descriptives.csv")
    write_csv_df(df_welch, AGG_DIR / "stat_welch_anova.csv")
    write_csv_df(df_gh, AGG_DIR / "stat_games_howell_effect_sizes.csv")

    g4_qe_stats: dict[str, Any] | None = None
    if has_g4_qe:
        g4_qe_stats = paired_comparison_stats(
            df_g4_sent["cometkiwi_noisy_qe"],
            df_g4_sent["cometkiwi_clean_qe"],
            metric_label="CometKiwi QE (wmt22-cometkiwi-da)",
            alpha=alpha,
            n_bootstrap=n_boot,
            seed=seed,
        )
        write_csv_df(pd.DataFrame([g4_qe_stats]), AGG_DIR / "stat_g4_cometkiwi_paired.csv")

    write_statistical_report_md(df_desc, df_welch, df_gh, g4_qe_stats)

    # 4. Build global audit report & config snapshot
    build_global_audit_report(cfg, audits)
    snapshot = {
        "aggregated_at": datetime.now().isoformat(timespec="seconds"),
        "comet_da_present": has_comet_da,
        "cometkiwi_qe_present": has_g4_qe,
        "per_group_runtime_snapshots": {g: audits[g]["runtime"] for g in ["G0", "G1", "G2", "G3", "G4"]},
    }
    write_json(snapshot, AGG_DIR / "eval_config_snapshot.json")

    # 5. Generate publication-grade figures
    plot_part_a_figure(cfg, df_part_a_sum, has_comet=has_comet_da)
    plot_part_b_figure(df_g4_sent, df_g4_sum, has_qe=has_g4_qe)

    print("\n--- G0–G3 Summary ---")
    cols_show = ["group", "n", "chrf_pp_mean", "chrf_pp_std", "bertscore_f1_mean", "bertscore_f1_std"]
    if has_comet_da:
        cols_show += ["comet_da_mean", "comet_da_std"]
    print(df_part_a_sum[cols_show].to_string(index=False))
    print("\n--- Welch's ANOVA ---")
    print(df_welch[["metric", "welch_f", "df1", "df2", "welch_p", "sig_stars", "omega_sq_welch"]].to_string(index=False))


if __name__ == "__main__":
    main()
