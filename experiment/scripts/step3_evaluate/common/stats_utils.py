"""
Four-Step Statistical Inference Module for Step 3 Evaluation
============================================================
Implements rigorous, heteroscedasticity-safe statistical testing across G0-G3:
  Step 1: Descriptive Statistics (Mean, SD, SE, 95% CI, Median, Q1, Q3, IQR, Min, Max)
          + Assumption Diagnostics (Shapiro-Wilk normality, Brown-Forsythe Levene variance test)
  Step 2: Welch's One-Way ANOVA (F_welch, df1, df2, p) + Kruskal-Wallis H robustness check
  Step 3: Games-Howell Post-Hoc Pairwise Comparisons (exact studentized range p_adj + 95% CI)
  Step 4: Effect Sizes + 95% CI:
          - Omnibus: Welch-adjusted omega-squared (ω²) + stratified Bootstrap 95% CI
          - Pairwise: Hedges' g + stratified Bootstrap 95% CI (plus Games-Howell ΔMean 95% CI)

Also includes paired statistical testing (paired t-test, Wilcoxon signed-rank, paired Hedges' g_z)
for G4 CometKiwi QE (noisy vs. corrected inputs).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _hedges_g_magnitude(g: float) -> str:
    ag = abs(g)
    if ag < 0.2:
        return "negligible"
    if ag < 0.5:
        return "small"
    if ag < 0.8:
        return "medium"
    return "large"


def _sig_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def compute_descriptives(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    group_order: list[str],
    metric_label: str,
) -> list[dict[str, Any]]:
    """Step 1: Per-group descriptive statistics (Mean, SD, Median, IQR, 95% CI, Shapiro-Wilk)."""
    rows: list[dict[str, Any]] = []
    for g in group_order:
        vals = pd.to_numeric(df.loc[df[group_col] == g, metric_col], errors="coerce").dropna().to_numpy(dtype=float)
        n = len(vals)
        if n == 0:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 1 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        q1, med, q3 = [float(x) for x in np.percentile(vals, [25, 50, 75])]
        if 3 <= n <= 5000 and sd > 0:
            sw_stat, sw_p = stats.shapiro(vals)
            sw_w, sw_pval = round(float(sw_stat), 4), round(float(sw_p), 6)
        else:
            sw_w, sw_pval = float("nan"), float("nan")
        rows.append(
            {
                "metric": metric_label,
                "group": g,
                "n": n,
                "mean": round(mean, 4),
                "sd": round(sd, 4),
                "se": round(se, 4),
                "ci95_low": round(mean - t_crit * se, 4),
                "ci95_high": round(mean + t_crit * se, 4),
                "median": round(med, 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "shapiro_w": sw_w,
                "shapiro_p": sw_pval,
            }
        )
    return rows


def _welch_anova_core(arrays: list[np.ndarray]) -> tuple[float, float, float, float, float]:
    """Exact Welch (1951) one-way ANOVA returning (F_welch, df1, df2, p_value, omega_sq_welch)."""
    k = len(arrays)
    ns = np.array([len(a) for a in arrays], dtype=float)
    means = np.array([np.mean(a) for a in arrays], dtype=float)
    variances = np.array([np.var(a, ddof=1) for a in arrays], dtype=float)

    # Guard against zero variance
    if np.any(variances <= 0):
        return float("nan"), float(k - 1), float("nan"), float("nan"), float("nan")

    weights = ns / variances
    w_sum = float(np.sum(weights))
    grand_mean_w = float(np.sum(weights * means) / w_sum)

    num = float(np.sum(weights * (means - grand_mean_w) ** 2) / (k - 1))
    lam_term = float(np.sum(((1.0 - weights / w_sum) ** 2) / (ns - 1.0)))
    denom = 1.0 + (2.0 * (k - 2.0) / (k ** 2 - 1.0)) * lam_term

    f_welch = num / denom
    df1 = float(k - 1)
    df2 = (k ** 2 - 1.0) / (3.0 * lam_term) if lam_term > 0 else float(np.sum(ns) - k)
    p_val = float(stats.f.sf(f_welch, df1, df2))

    # Welch-adjusted omega-squared (est. omega^2 = df1*(F-1) / (df1*(F-1) + N), clipped >= 0)
    n_total = float(np.sum(ns))
    est_num = df1 * (f_welch - 1.0)
    omega_sq = max(0.0, est_num / (est_num + n_total)) if (est_num + n_total) > 0 else 0.0
    return f_welch, df1, df2, p_val, omega_sq


def welch_oneway_anova(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    group_order: list[str],
    metric_label: str,
    alpha: float = 0.05,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Step 2 + Step 4 (Omnibus): Welch's ANOVA + Levene + Kruskal-Wallis + Welch ω² (95% Boot CI)."""
    arrays = [
        pd.to_numeric(df.loc[df[group_col] == g, metric_col], errors="coerce").dropna().to_numpy(dtype=float)
        for g in group_order
    ]
    f_w, df1, df2, p_w, omega_sq = _welch_anova_core(arrays)
    lev_stat, lev_p = stats.levene(*arrays, center="median")
    kw_h, kw_p = stats.kruskal(*arrays)

    # Stratified bootstrap 95% CI for Welch-adjusted omega-squared
    rng = np.random.default_rng(seed)
    boot_omegas = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        b_arrs = [a[rng.integers(0, len(a), size=len(a))] for a in arrays]
        _, _, _, _, om = _welch_anova_core(b_arrs)
        boot_omegas[b] = om
    valid_boot = boot_omegas[~np.isnan(boot_omegas)]
    om_low = float(np.percentile(valid_boot, 2.5)) if len(valid_boot) else float("nan")
    om_high = float(np.percentile(valid_boot, 97.5)) if len(valid_boot) else float("nan")

    return {
        "metric": metric_label,
        "n_groups": len(group_order),
        "n_total": int(sum(len(a) for a in arrays)),
        "levene_stat": round(float(lev_stat), 4),
        "levene_p": round(float(lev_p), 6),
        "welch_f": round(float(f_w), 4),
        "df1": int(df1),
        "df2": round(float(df2), 2),
        "welch_p": float(f"{p_w:.6e}") if p_w < 1e-4 else round(float(p_w), 6),
        "significant": bool(p_w < alpha),
        "sig_stars": _sig_stars(p_w),
        "omega_sq_welch": round(float(omega_sq), 4),
        "omega_sq_ci95_low": round(om_low, 4),
        "omega_sq_ci95_high": round(om_high, 4),
        "kruskal_h": round(float(kw_h), 4),
        "kruskal_p": float(f"{kw_p:.6e}") if kw_p < 1e-4 else round(float(kw_p), 6),
    }


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if sp <= 0:
        return 0.0
    d = (np.mean(a) - np.mean(b)) / sp
    j = 1.0 - 3.0 / (4.0 * (na + nb - 2) - 1.0)
    return float(d * j)


def games_howell_with_effect_sizes(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    group_order: list[str],
    metric_label: str,
    alpha: float = 0.05,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Step 3 + Step 4 (Pairwise): Exact Games-Howell post-hoc + Hedges' g + 95% CIs."""
    k = len(group_order)
    data = {
        g: pd.to_numeric(df.loc[df[group_col] == g, metric_col], errors="coerce").dropna().to_numpy(dtype=float)
        for g in group_order
    }
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for gA, gB in combinations(group_order, 2):
        a, b = data[gA], data[gB]
        na, nb = len(a), len(b)
        ma, mb = float(np.mean(a)), float(np.mean(b))
        va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))

        diff = ma - mb
        se_gh = float(np.sqrt(va / na + vb / nb))
        t_stat = diff / se_gh if se_gh > 0 else 0.0
        q_stat = float(np.sqrt(2.0) * abs(t_stat))

        num_df = (va / na + vb / nb) ** 2
        den_df = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
        df_w = float(num_df / den_df) if den_df > 0 else float(na + nb - 2)

        p_adj = float(stats.studentized_range.sf(q_stat, k, df_w))
        q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_w))
        half_w = (q_crit / np.sqrt(2.0)) * se_gh

        g_val = _hedges_g(a, b)
        boot_g = np.empty(n_bootstrap, dtype=float)
        for idx in range(n_bootstrap):
            ba = a[rng.integers(0, na, size=na)]
            bb = b[rng.integers(0, nb, size=nb)]
            boot_g[idx] = _hedges_g(ba, bb)
        g_low, g_high = float(np.percentile(boot_g, 2.5)), float(np.percentile(boot_g, 97.5))

        rows.append(
            {
                "metric": metric_label,
                "group_A": gA,
                "group_B": gB,
                "mean_A": round(ma, 4),
                "mean_B": round(mb, 4),
                "mean_diff": round(diff, 4),
                "se_diff": round(se_gh, 4),
                "ci95_diff_low": round(diff - half_w, 4),
                "ci95_diff_high": round(diff + half_w, 4),
                "t_stat": round(t_stat, 4),
                "df_welch": round(df_w, 2),
                "p_adj_gh": float(f"{p_adj:.6e}") if p_adj < 1e-4 else round(p_adj, 6),
                "significant": bool(p_adj < alpha),
                "sig_stars": _sig_stars(p_adj),
                "hedges_g": round(g_val, 4),
                "hedges_g_ci95_low": round(g_low, 4),
                "hedges_g_ci95_high": round(g_high, 4),
                "effect_magnitude": _hedges_g_magnitude(g_val),
            }
        )
    return rows


def paired_comparison_stats(
    vals_noisy: pd.Series,
    vals_clean: pd.Series,
    metric_label: str,
    alpha: float = 0.05,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired statistical comparison for G4 QE (Noisy input translation vs. Clean input translation)."""
    pair_df = pd.DataFrame(
        {
            "noisy": pd.to_numeric(vals_noisy, errors="coerce"),
            "clean": pd.to_numeric(vals_clean, errors="coerce"),
        }
    ).dropna()
    n = len(pair_df)
    if n < 3:
        return {"metric": metric_label, "n_pairs": n, "status": "insufficient_data"}

    x = pair_df["noisy"].to_numpy(dtype=float)
    y = pair_df["clean"].to_numpy(dtype=float)
    d = x - y
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))

    t_stat, p_t = stats.ttest_rel(x, y)
    nonzero_d = d[d != 0]
    if len(nonzero_d) > 0:
        w_stat, p_w = stats.wilcoxon(x, y)
    else:
        w_stat, p_w = 0.0, 1.0

    # Paired Hedges' g_z
    j = 1.0 - 3.0 / (4.0 * (n - 1) - 1.0)
    gz = float((mean_d / sd_d) * j) if sd_d > 0 else 0.0
    rng = np.random.default_rng(seed)
    boot_gz = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        bd = d[rng.integers(0, n, size=n)]
        bsd = np.std(bd, ddof=1)
        boot_gz[b] = float((np.mean(bd) / bsd) * j) if bsd > 0 else 0.0
    gz_low, gz_high = float(np.percentile(boot_gz, 2.5)), float(np.percentile(boot_gz, 97.5))

    return {
        "metric": metric_label,
        "n_pairs": n,
        "noisy_mean": round(float(np.mean(x)), 4),
        "noisy_sd": round(float(np.std(x, ddof=1)), 4),
        "noisy_median": round(float(np.median(x)), 4),
        "noisy_iqr": round(float(np.percentile(x, 75) - np.percentile(x, 25)), 4),
        "clean_mean": round(float(np.mean(y)), 4),
        "clean_sd": round(float(np.std(y, ddof=1)), 4),
        "clean_median": round(float(np.median(y)), 4),
        "clean_iqr": round(float(np.percentile(y, 75) - np.percentile(y, 25)), 4),
        "mean_diff_noisy_minus_clean": round(mean_d, 4),
        "ci95_diff_low": round(mean_d - t_crit * se_d, 4),
        "ci95_diff_high": round(mean_d + t_crit * se_d, 4),
        "paired_t": round(float(t_stat), 4),
        "paired_t_p": float(f"{p_t:.6e}") if p_t < 1e-4 else round(float(p_t), 6),
        "wilcoxon_stat": round(float(w_stat), 4),
        "wilcoxon_p": float(f"{p_w:.6e}") if p_w < 1e-4 else round(float(p_w), 6),
        "significant": bool(p_t < alpha),
        "sig_stars": _sig_stars(float(p_t)),
        "hedges_gz": round(gz, 4),
        "hedges_gz_ci95_low": round(gz_low, 4),
        "hedges_gz_ci95_high": round(gz_high, 4),
        "effect_magnitude": _hedges_g_magnitude(gz),
    }
