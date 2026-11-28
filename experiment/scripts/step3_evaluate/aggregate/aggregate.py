#!/usr/bin/env python3
"""
Step 3 Cross-Group Aggregation & Visualization Script
=====================================================
- STRICT RULE: Reads ONLY pre-computed per-group outputs from `./experiment/quality/G0..G4/`.
  NEVER recomputes chrF++ or BERTScore-F1!
- Outputs everything to `./experiment/quality/aggregate/`:
    - part_a_g0_g3_group_summary.csv
    - part_a_g0_g3_all_sentence_scores.csv
    - part_a_lowest15_chrf_global.csv
    - part_a_lowest15_bertscore_global.csv
    - part_b_g4_summary.csv
    - data_quality_report.md
    - eval_config_snapshot.json
    - figures/fig1_g0_g3_auto_metrics.png
    - figures/fig1b_g4_noise_consistency.png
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
                    f"`{', '.join(a['ref_cn_traditional_char_ids'])}` (kept intact, not silently dropped)."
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
            "- **In-memory CJK whitespace normalization for `chrF++`**: Strips whitespace strictly between adjacent Chinese characters "
            "`(?<=[\\u4e00-\\u9fff])\\s+(?=[\\u4e00-\\u9fff]) -> ''` in memory before `chrF++` scoring to remove TED2020/OpenSubtitles "
            "subtitle line-break spaces without altering raw CSV files. `bert-base-chinese` natively ignores Chinese whitespace.",
        ]
    )
    lines.extend(details)

    for supp in cfg.get("supplemental_files_excluded_from_main_eval", []):
        sp = RESULTS_DIR / supp
        if sp.exists():
            _, srows = read_csv_rows(sp)
            lines.append(
                f"- **Supplemental file excluded from Part A/B & 100-row human sample**: `{supp}` "
                f"({len(srows)} rows, monolingual Reddit EN source from MTNT without `ref_cn`; preserved in `results/` for optional qualitative examples)."
            )

    out_path = AGG_DIR / "data_quality_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def plot_part_a_figure(cfg: dict[str, Any], df_sum: pd.DataFrame) -> None:
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.edgecolor": "#374151", "axes.linewidth": 0.9}
    )
    groups = ["G0", "G1", "G2", "G3"]
    labels = [cfg["groups"][g]["short_label"] for g in groups]
    colors = ["#2563EB", "#0D9488", "#D97706", "#E11D48"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    x = np.arange(len(groups))

    # Panel A: chrF++
    ax = axes[0]
    means = [float(df_sum.loc[df_sum["group"] == g, "chrf_pp_mean"].iloc[0]) for g in groups]
    stds = [float(df_sum.loc[df_sum["group"] == g, "chrf_pp_std"].iloc[0]) for g in groups]
    bars = ax.bar(
        x, means, yerr=stds, capsize=5, width=0.56, color=colors, alpha=0.88,
        edgecolor="#1F2937", linewidth=0.8, error_kw={"elinewidth": 1.2, "ecolor": "#1F2937"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("chrF++ Score (0–100)", fontsize=11, fontweight="bold")
    ax.set_title("A. Surface / Character-Word Overlap (chrF++)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) + 14)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2, m + s + 1.8, f"{m:.1f}\n(±{s:.1f})",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111827",
        )

    # Panel B: BERTScore-F1
    ax = axes[1]
    b_means = [float(df_sum.loc[df_sum["group"] == g, "bertscore_f1_mean"].iloc[0]) for g in groups]
    b_stds = [float(df_sum.loc[df_sum["group"] == g, "bertscore_f1_std"].iloc[0]) for g in groups]
    bars2 = ax.bar(
        x, b_means, yerr=b_stds, capsize=5, width=0.56, color=colors, alpha=0.88,
        edgecolor="#1F2937", linewidth=0.8, error_kw={"elinewidth": 1.2, "ecolor": "#1F2937"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("BERTScore-F1 (bert-base-chinese)", fontsize=11, fontweight="bold")
    ax.set_title("B. Contextual Semantic Similarity (BERTScore-F1)", fontsize=11.5, fontweight="bold", pad=10)
    y_min = max(0.0, min(m - s for m, s in zip(b_means, b_stds)) - 0.12)
    ax.set_ylim(y_min, 1.04)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, m, s in zip(bars2, b_means, b_stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2, min(m + s + 0.012, 0.99), f"{m:.3f}\n(±{s:.3f})",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111827",
        )

    fig.suptitle(
        "Google Translate (En → Zh) Reference-Based Automatic Evaluation Across G0–G3 (n = 100 / group)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Note: Automatic metrics measure similarity against human Chinese references and are distinct from human Adequacy/Fluency scores. G4 is evaluated separately.",
        ha="center", fontsize=8.8, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path = FIG_DIR / "fig1_g0_g3_auto_metrics.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def plot_part_b_figure(df_g4: pd.DataFrame, df_g4_sum: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)

    ax = axes[0]
    m = float(df_g4_sum["chrf_pp_consistency_mean"].iloc[0])
    s = float(df_g4_sum["chrf_pp_consistency_std"].iloc[0])
    ax.hist(df_g4["chrf_pp_consistency"], bins=16, color="#6366F1", alpha=0.82, edgecolor="#1F2937", linewidth=0.7)
    ax.axvline(m, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean = {m:.1f} (±{s:.1f})")
    ax.set_xlabel("chrF++ Consistency (Noisy vs. Corrected Input)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Sentence Pairs", fontsize=10, fontweight="bold")
    ax.set_title("A. Surface Output Consistency (chrF++)", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    bm = float(df_g4_sum["bertscore_f1_consistency_mean"].iloc[0])
    bs = float(df_g4_sum["bertscore_f1_consistency_std"].iloc[0])
    ax.hist(df_g4["bertscore_f1_consistency"], bins=16, color="#0EA5E9", alpha=0.82, edgecolor="#1F2937", linewidth=0.7)
    ax.axvline(bm, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean = {bm:.3f} (±{bs:.3f})")
    ax.set_xlabel("BERTScore-F1 Consistency (bert-base-chinese)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Sentence Pairs", fontsize=10, fontweight="bold")
    ax.set_title("B. Semantic Output Consistency (BERTScore-F1)", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    exact_cnt = int(df_g4_sum["exact_output_match_count"].iloc[0])
    fig.suptitle(
        f"G4 (Noisy / JFLEG) Output-Consistency Distribution (n = 100 pairs; {exact_cnt} exact output matches)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Caution: Consistency compares Google Translate outputs on erroneous vs. corrected English inputs; it measures stability under noise, NOT translation correctness.",
        ha="center", fontsize=8.8, color="#4B5563", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    out_path = FIG_DIR / "fig1b_g4_noise_consistency.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  [saved] {out_path.relative_to(EXPERIMENT_DIR.parent)}")


def main() -> None:
    print("=== [Aggregate] Reading pre-computed G0–G4 outputs (NO metric recomputation) ===")
    cfg = load_config()
    top_k = int(cfg["top_k_lowest"])
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify and read all G0-G3 pre-computed outputs
    part_a_summaries: list[pd.DataFrame] = []
    part_a_sentences: list[pd.DataFrame] = []
    audits: dict[str, dict[str, Any]] = {}

    for gkey in ["G0", "G1", "G2", "G3"]:
        gdir = QUALITY_DIR / gkey
        sum_df = pd.read_csv(require_file(gdir / "summary.csv", gkey), encoding="utf-8-sig")
        sent_df = pd.read_csv(require_file(gdir / "sentence_scores.csv", gkey), encoding="utf-8-sig")
        audits[gkey] = read_json(require_file(gdir / "audit.json", gkey))

        # Standardize a linguistic_tag column ONLY for the cross-group Top-15 view
        if "idiom" in sent_df.columns:
            sent_df["linguistic_tag"] = sent_df["idiom"]
        elif "syntax_type" in sent_df.columns:
            sent_df["linguistic_tag"] = sent_df["syntax_type"]
        elif "slang_matched" in sent_df.columns:
            sent_df["linguistic_tag"] = sent_df["slang_matched"]
        else:
            sent_df["linguistic_tag"] = ""

        part_a_summaries.append(sum_df)
        part_a_sentences.append(
            sent_df[
                [
                    "group", "group_label", "id", "source_en", "ref_cn", "google_zh",
                    "linguistic_tag", "word_count", "chrf_pp", "bertscore_f1",
                ]
            ]
        )

    df_part_a_sum = pd.concat(part_a_summaries, ignore_index=True)
    df_part_a_all = pd.concat(part_a_sentences, ignore_index=True)

    write_csv_df(df_part_a_sum, AGG_DIR / "part_a_g0_g3_group_summary.csv")
    write_csv_df(df_part_a_all, AGG_DIR / "part_a_g0_g3_all_sentence_scores.csv")

    export_cols = [
        "group", "id", "source_en", "ref_cn", "google_zh",
        "linguistic_tag", "chrf_pp", "bertscore_f1",
    ]
    write_csv_df(
        df_part_a_all.sort_values("chrf_pp", ascending=True).head(top_k)[export_cols],
        AGG_DIR / "part_a_lowest15_chrf_global.csv",
    )
    write_csv_df(
        df_part_a_all.sort_values("bertscore_f1", ascending=True).head(top_k)[export_cols],
        AGG_DIR / "part_a_lowest15_bertscore_global.csv",
    )

    # 2. Verify and read G4 pre-computed outputs (strictly separate from Part A)
    g4_dir = QUALITY_DIR / "G4"
    df_g4_sum = pd.read_csv(require_file(g4_dir / "summary.csv", "G4"), encoding="utf-8-sig")
    df_g4_sent = pd.read_csv(require_file(g4_dir / "consistency_scores.csv", "G4"), encoding="utf-8-sig")
    audits["G4"] = read_json(require_file(g4_dir / "audit.json", "G4"))
    write_csv_df(df_g4_sum, AGG_DIR / "part_b_g4_summary.csv")

    # 3. Build global data quality report & runtime config snapshot
    build_global_audit_report(cfg, audits)
    snapshot = {
        "aggregated_at": datetime.now().isoformat(timespec="seconds"),
        "per_group_runtime_snapshots": {g: audits[g]["runtime"] for g in ["G0", "G1", "G2", "G3", "G4"]},
    }
    write_json(snapshot, AGG_DIR / "eval_config_snapshot.json")

    # 4. Generate separate publication-grade figures for Part A and Part B
    plot_part_a_figure(cfg, df_part_a_sum)
    plot_part_b_figure(df_g4_sent, df_g4_sum)

    print("\n--- Aggregated Part A Summary (G0–G3) ---")
    print(df_part_a_sum[["group", "n", "chrf_pp_mean", "chrf_pp_std", "bertscore_f1_mean", "bertscore_f1_std"]].to_string(index=False))
    print("\n--- Aggregated Part B Summary (G4 Consistency Only) ---")
    print(df_g4_sum[["group", "n_pairs", "exact_output_match_count", "chrf_pp_consistency_mean", "chrf_pp_consistency_std", "bertscore_f1_consistency_mean", "bertscore_f1_consistency_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
