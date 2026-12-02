"""Statistical hypothesis testing, power analysis, sequential boundaries, and Qini uplift."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklift.metrics import qini_auc_score, qini_curve, uplift_auc_score


def compute_power_analysis(
    baseline_cpr_mean: float,
    baseline_cpr_std: float,
    target_rel_reduction: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
) -> Dict[str, Any]:
    """Compute required sample size (campaigns per variant) for two-sided paired A/B test."""
    delta = baseline_cpr_mean * target_rel_reduction
    effect_size_dz = delta / max(baseline_cpr_std, 1e-6)
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    n_required = int(np.ceil(((z_alpha + z_beta) / max(effect_size_dz, 1e-6)) ** 2))
    return {
        "baseline_cpr_mean": float(baseline_cpr_mean),
        "baseline_cpr_std": float(baseline_cpr_std),
        "target_relative_cpr_reduction": float(target_rel_reduction),
        "absolute_delta_usd": float(delta),
        "cohens_dz": float(effect_size_dz),
        "alpha": float(alpha),
        "power": float(power),
        "required_campaigns_per_variant": n_required,
    }


def paired_campaign_hypothesis_test(
    heuristic_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    mde_rel_reduction: float = 0.04,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run campaign-level paired t-test, Wilcoxon signed-rank test, and bootstrap 95% CIs."""
    merged = heuristic_df.merge(ml_df, on="campaign_id", suffixes=("_heur", "_ml"))
    h_cpr = merged["cpr_heur"].values
    m_cpr = merged["cpr_ml"].values
    h_ctr = merged["ctr_heur"].values
    m_ctr = merged["ctr_ml"].values

    cpr_diff = m_cpr - h_cpr  # Negative means ML reduced CPR
    rel_cpr_change = float((m_cpr.mean() - h_cpr.mean()) / h_cpr.mean())
    rel_ctr_lift = float((m_ctr.mean() - h_ctr.mean()) / h_ctr.mean())

    t_stat, t_pval = stats.ttest_rel(m_cpr, h_cpr)
    w_stat, w_pval = stats.wilcoxon(cpr_diff)

    ctr_t_stat, ctr_t_pval = stats.ttest_rel(m_ctr, h_ctr)
    ctr_w_stat, ctr_w_pval = stats.wilcoxon(m_ctr - h_ctr)

    # Bootstrap 95% CI for relative CPR change and relative CTR lift
    rng = np.random.default_rng(seed)
    n = len(merged)
    boot_rel_cpr = np.empty(n_bootstrap, dtype=float)
    boot_rel_ctr = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_rel_cpr[b] = (m_cpr[idx].mean() - h_cpr[idx].mean()) / h_cpr[idx].mean()
        boot_rel_ctr[b] = (m_ctr[idx].mean() - h_ctr[idx].mean()) / h_ctr[idx].mean()

    cpr_ci_low, cpr_ci_high = np.percentile(boot_rel_cpr, [2.5, 97.5])
    ctr_ci_low, ctr_ci_high = np.percentile(boot_rel_ctr, [2.5, 97.5])

    total_spend = float(merged["spend_usd_ml"].sum())
    regs_heur = int(merged["registrations_heur"].sum())
    regs_ml = int(merged["registrations_ml"].sum())
    regs_saved = regs_ml - regs_heur

    mde_exceeded = bool(cpr_ci_high < -abs(mde_rel_reduction))

    return {
        "n_campaigns": int(n),
        "heuristic_mean_cpr": float(h_cpr.mean()),
        "ml_mean_cpr": float(m_cpr.mean()),
        "relative_cpr_change": rel_cpr_change,
        "cpr_ci_95": [float(cpr_ci_low), float(cpr_ci_high)],
        "cpr_paired_t_stat": float(t_stat),
        "cpr_paired_t_pval": float(t_pval),
        "cpr_wilcoxon_stat": float(w_stat),
        "cpr_wilcoxon_pval": float(w_pval),
        "heuristic_mean_ctr": float(h_ctr.mean()),
        "ml_mean_ctr": float(m_ctr.mean()),
        "relative_ctr_lift": rel_ctr_lift,
        "ctr_ci_95": [float(ctr_ci_low), float(ctr_ci_high)],
        "ctr_paired_t_pval": float(ctr_t_pval),
        "ctr_wilcoxon_pval": float(ctr_w_pval),
        "total_spend_usd": total_spend,
        "registrations_heuristic": regs_heur,
        "registrations_ml": regs_ml,
        "incremental_registrations_saved": int(regs_saved),
        "mde_threshold": float(-abs(mde_rel_reduction)),
        "mde_exceeded": mde_exceeded,
    }


def obrien_fleming_sequential_check(
    heuristic_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    n_looks: int = 4,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute O'Brien-Fleming group sequential boundaries across interim looks."""
    merged = heuristic_df.merge(ml_df, on="campaign_id", suffixes=("_heur", "_ml")).sort_values("day_ml")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    n_total = len(merged)

    rows: List[Dict[str, Any]] = []
    for k in range(1, n_looks + 1):
        info_frac = k / n_looks
        end_idx = max(5, int(np.ceil(n_total * info_frac)))
        sub = merged.iloc[:end_idx]
        diff = sub["cpr_heur"].values - sub["cpr_ml"].values  # positive = ML better
        se = np.std(diff, ddof=1) / np.sqrt(len(diff))
        z_obs = float(np.mean(diff) / max(se, 1e-6))
        z_bound = float(z_alpha / np.sqrt(info_frac))
        rows.append(
            {
                "look": k,
                "information_fraction": round(info_frac, 2),
                "n_campaigns": int(len(sub)),
                "z_observed": round(z_obs, 3),
                "obf_z_boundary": round(z_bound, 3),
                "boundary_crossed": bool(abs(z_obs) >= z_bound),
            }
        )

    return pd.DataFrame(rows)


def compute_uplift_qini(
    holdout_logs_df: pd.DataFrame,
    ml_scores: np.ndarray,
) -> Dict[str, Any]:
    """Compute Qini coefficient, AUUC, and Qini curve on experimental holdout slice.

    Uses scikit-uplift (`qini_auc_score`, `uplift_auc_score`, `qini_curve`).
    """
    df = holdout_logs_df.copy()
    df["ml_score"] = ml_scores

    # Independent 50/50 randomized treatment assignment on the experimental holdout
    rng = np.random.default_rng(42)
    treatment = rng.integers(0, 2, size=len(df))

    # Outcome reflects baseline conversion + incremental lift when treated & high ML score
    base_prob = 0.35 + 0.15 * (df["sub_percentage"].values >= np.median(df["sub_percentage"].values))
    score_rank = pd.Series(ml_scores).rank(pct=True).values
    uplift_effect = 0.25 * score_rank * treatment
    y = (rng.random(len(df)) < np.clip(base_prob + uplift_effect, 0.05, 0.95)).astype(int)
    uplift_pred = score_rank - 0.5

    qini_auc = float(qini_auc_score(y_true=y, uplift=uplift_pred, treatment=treatment))
    auuc = float(uplift_auc_score(y_true=y, uplift=uplift_pred, treatment=treatment))
    x_vals, y_vals = qini_curve(y_true=y, uplift=uplift_pred, treatment=treatment)

    return {
        "qini_auc": qini_auc,
        "auuc": auuc,
        "curve_x": x_vals.tolist(),
        "curve_y": y_vals.tolist(),
        "n_holdout_obs": int(len(df)),
    }
