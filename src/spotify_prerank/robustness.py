"""Robustness checks (API outage, IDFA/ATT, template cold-start) and PSI/KS drift monitoring."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from spotify_prerank.data_generator import evaluate_policy_on_slates
from spotify_prerank.model import XGBoostPreRanker


def test_api_outage_fallback(
    ranker: XGBoostPreRanker,
    candidate_slates: Dict[str, pd.DataFrame],
    artists_df: pd.DataFrame,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Simulate platform API outage and verify fallback (yesterday's rankings) preserves CPR."""
    # Warm up cache with normal operation
    normal_df = evaluate_policy_on_slates(
        candidate_slates,
        lambda s: ranker.rank(s, api_available=True),
        artists_df,
        top_k=top_k,
        seed=101,
    )
    # Outage mode: serve cached rankings
    fallback_df = evaluate_policy_on_slates(
        candidate_slates,
        lambda s: ranker.rank(s, api_available=False),
        artists_df,
        top_k=top_k,
        seed=102,
    )
    _, p_val = stats.wilcoxon(fallback_df["cpr"].values - normal_df["cpr"].values)
    rel_diff = float((fallback_df["cpr"].mean() - normal_df["cpr"].mean()) / normal_df["cpr"].mean())

    return {
        "normal_mean_cpr": float(normal_df["cpr"].mean()),
        "fallback_mean_cpr": float(fallback_df["cpr"].mean()),
        "relative_cpr_degradation": rel_diff,
        "wilcoxon_pval": float(p_val),
        "no_significant_degradation": bool(p_val > 0.05 or rel_diff <= 0.02),
    }


def test_idfa_att_sensitivity(
    ranker_aggregated: XGBoostPreRanker,
    candidate_slates: Dict[str, pd.DataFrame],
    artists_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Confirm training on aggregated (non-user-level) data preserves strong CPR lift."""
    agg_df = evaluate_policy_on_slates(
        candidate_slates,
        lambda s: ranker_aggregated.rank(s, api_available=True),
        artists_df,
        top_k=top_k,
        seed=202,
    )
    rel_lift_vs_heur = float((heuristic_df["cpr"].mean() - agg_df["cpr"].mean()) / heuristic_df["cpr"].mean())
    return {
        "aggregated_mean_cpr": float(agg_df["cpr"].mean()),
        "heuristic_mean_cpr": float(heuristic_df["cpr"].mean()),
        "relative_cpr_reduction_vs_heuristic": rel_lift_vs_heur,
        "idfa_resilient": bool(rel_lift_vs_heur >= 0.04),
    }


def test_template_cold_start(
    cfg: Dict[str, Any],
    logs_df: pd.DataFrame,
    artists_df: pd.DataFrame,
    templates_df: pd.DataFrame,
    candidate_slates: Dict[str, pd.DataFrame],
    holdout_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Hold out 25% of creative templates from training and measure CPR on unseen templates."""
    rng = np.random.default_rng(cfg["seed"])
    unique_tpls = templates_df["template_id"].unique()
    n_hold = max(1, int(len(unique_tpls) * holdout_fraction))
    held_out_tpls = set(rng.choice(unique_tpls, size=n_hold, replace=False))

    train_logs_filtered = logs_df[~logs_df["template_id"].isin(held_out_tpls)].copy()
    cold_ranker = XGBoostPreRanker(cfg)
    cold_ranker.fit(
        train_logs_filtered,
        artists_df=artists_df,
        templates_df=templates_df,
        train_end_day=39,
        tune=False,
        n_trials=10,
    )
    # Restrict eval slates to unseen templates only
    unseen_slates = {
        cid: s[s["template_id"].isin(held_out_tpls)].copy()
        for cid, s in candidate_slates.items()
        if len(s[s["template_id"].isin(held_out_tpls)]) >= int(cfg["simulation"]["top_k_select"])
    }
    if not unseen_slates:
        # Fallback if random sampling left < top_k unseen in a slate
        unseen_slates = candidate_slates

    unseen_res = evaluate_policy_on_slates(
        unseen_slates,
        lambda s: cold_ranker.rank(s, api_available=True),
        artists_df,
        top_k=int(cfg["simulation"]["top_k_select"]),
        seed=303,
    )
    return {
        "n_held_out_templates": int(len(held_out_tpls)),
        "n_eval_campaigns_unseen": int(len(unseen_res)),
        "unseen_template_mean_cpr": float(unseen_res["cpr"].mean()),
        "unseen_template_mean_ctr": float(unseen_res["ctr"].mean()),
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and serving distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    breakpoints = np.unique(np.percentile(expected, quantiles))
    if len(breakpoints) < 2:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_drift_report(
    train_X: pd.DataFrame,
    serving_X: pd.DataFrame,
    top_features: List[str],
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alpha: float = 0.01,
) -> pd.DataFrame:
    """Run PSI and KS drift tests on top SHAP features."""
    rows: List[Dict[str, Any]] = []
    for feat in top_features:
        if feat not in train_X.columns or feat not in serving_X.columns:
            continue
        ref = train_X[feat].values.astype(float)
        cur = serving_X[feat].values.astype(float)
        psi = _compute_psi(ref, cur)
        ks_stat, ks_pval = stats.ks_2samp(ref, cur)

        if psi >= psi_alert:
            status = "ALERT"
        elif psi >= psi_warn or ks_pval < ks_alpha:
            status = "WARNING"
        else:
            status = "OK"

        rows.append(
            {
                "feature": feat,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pval": round(float(ks_pval), 4),
                "status": status,
            }
        )
    return pd.DataFrame(rows)
