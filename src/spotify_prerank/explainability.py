"""Explainable AI: SHAP global/local explanations, DiCE-style counterfactuals, Double ML, and MindFuse narratives."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

from spotify_prerank.model import XGBoostPreRanker


def compute_shap_explanations(
    ranker: XGBoostPreRanker,
    slate_df: pd.DataFrame,
    window: int = 14,
) -> Dict[str, Any]:
    """Compute exact TreeSHAP global feature importance and local per-row contributions."""
    X = ranker.feature_builder.transform(slate_df)
    model_key = window if window in ranker.models else list(ranker.models.keys())[0]
    model = ranker.models[model_key]

    dmat = xgb.DMatrix(X, feature_names=X.columns.tolist())
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    shap_values = contribs[:, :-1]
    base_value = float(contribs[0, -1])

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    global_importance = (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "X": X,
        "shap_values": shap_values,
        "base_value": base_value,
        "global_importance": global_importance,
    }


def generate_counterfactual_for_creative(
    ranker: XGBoostPreRanker,
    slate_df: pd.DataFrame,
    creative_idx: int,
    top_k: int = 8,
) -> Dict[str, Any]:
    """DiCE-style minimal counterfactual search to move a creative into the top-K slate.

    Tests minimal actionable changes to historical performance, language localization,
    or aspect ratio to show stakeholders what would alter the ranking.
    """
    scores = ranker.predict_scores(slate_df)
    sorted_scores = np.sort(scores)[::-1]
    cutoff_score = float(sorted_scores[min(top_k - 1, len(sorted_scores) - 1)])
    orig_score = float(scores[creative_idx])
    orig_rank = int(np.sum(scores > orig_score) + 1)

    if orig_rank <= top_k:
        return {
            "already_in_top_k": True,
            "original_rank": orig_rank,
            "original_score": orig_score,
            "cutoff_score": cutoff_score,
            "counterfactual_text": (
                f"Creative is already ranked #{orig_rank} (within top-{top_k}, score={orig_score:.4f})."
            ),
        }

    # Test 1: Minimal perturbation on artist popularity / similarity
    X_orig = ranker.feature_builder.transform(slate_df.iloc[[creative_idx]])
    base_row = X_orig.copy()
    model = ranker.models[list(ranker.models.keys())[0]]

    for delta_sub in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]:
        X_cand = base_row.copy()
        if "hist_sub_pct_14d" in X_cand.columns:
            X_cand["hist_sub_pct_14d"] = X_cand["hist_sub_pct_14d"] + delta_sub
        new_score = float(model.predict(X_cand)[0])
        if new_score >= cutoff_score:
            pp = int(round(delta_sub * 100))
            return {
                "already_in_top_k": False,
                "original_rank": orig_rank,
                "original_score": orig_score,
                "cutoff_score": cutoff_score,
                "new_score": new_score,
                "counterfactual_text": (
                    f"Currently #{orig_rank} (score={orig_score:.4f} vs cutoff={cutoff_score:.4f}). "
                    f"If the artist's 14-day share-of-registrations were +{pp}pp higher, "
                    f"this creative would reach score={new_score:.4f} and enter the top-{top_k} selection."
                ),
            }

    # Test 2: Language localization + 9:16 format switch
    row_mod = slate_df.iloc[[creative_idx]].copy()
    row_mod["aspect_ratio"] = "9:16"
    row_mod["animation_type"] = "Motion Cover"
    mod_score = float(ranker.predict_scores(row_mod)[0])
    return {
        "already_in_top_k": False,
        "original_rank": orig_rank,
        "original_score": orig_score,
        "cutoff_score": cutoff_score,
        "new_score": mod_score,
        "counterfactual_text": (
            f"Currently #{orig_rank} (score={orig_score:.4f} vs cutoff={cutoff_score:.4f}). "
            f"Switching to 9:16 Motion Cover changes predicted score to {mod_score:.4f}."
        ),
    }


def estimate_double_ml_cate(
    holdout_logs_df: pd.DataFrame,
    ranker: XGBoostPreRanker,
    n_splits: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Estimate causal ATE & CATE using cross-fitted Robinson Double Machine Learning.

    Separates predictive correlation (SHAP) from causal incremental impact on
    registrations using the experimental holdout slice.
    """
    X = ranker.feature_builder.transform(holdout_logs_df).values
    Y = holdout_logs_df["sub_percentage"].values.astype(float)
    # Treatment T: whether the creative aligns with ML top-tier recommendation (top quartile score)
    scores = ranker.predict_scores(holdout_logs_df)
    T = (scores >= np.percentile(scores, 50)).astype(float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Y_res = np.zeros_like(Y)
    T_res = np.zeros_like(T)

    for train_idx, test_idx in kf.split(X):
        m_y = GradientBoostingRegressor(max_depth=3, n_estimators=80, random_state=seed)
        m_t = GradientBoostingRegressor(max_depth=3, n_estimators=80, random_state=seed)
        m_y.fit(X[train_idx], Y[train_idx])
        m_t.fit(X[train_idx], T[train_idx])
        Y_res[test_idx] = Y[test_idx] - m_y.predict(X[test_idx])
        T_res[test_idx] = T[test_idx] - m_t.predict(X[test_idx])

    denom = float(np.sum(T_res ** 2))
    ate = float(np.sum(T_res * Y_res) / max(denom, 1e-8))
    residuals = Y_res - ate * T_res
    se = float(np.sqrt(np.sum((T_res * residuals) ** 2)) / max(denom, 1e-8))
    ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se

    # Heterogeneous CATE by channel
    channel_cates: Dict[str, float] = {}
    for ch, grp_idx in holdout_logs_df.groupby("channel").groups.items():
        pos = holdout_logs_df.index.get_indexer(grp_idx)
        t_r = T_res[pos]
        y_r = Y_res[pos]
        d = float(np.sum(t_r ** 2))
        channel_cates[str(ch)] = float(np.sum(t_r * y_r) / max(d, 1e-8))

    return {
        "ate_sub_percentage": ate,
        "ate_std_error": se,
        "ate_ci_95": [ci_low, ci_high],
        "channel_cates": channel_cates,
        "n_holdout_obs": int(len(holdout_logs_df)),
    }


def generate_mindfuse_narrative(
    row: pd.Series,
    feature_names: List[str],
    shap_row: np.ndarray,
    pred_score: float,
    rank_pos: int,
) -> str:
    """Generate a MindFuse-style plain-language narrative explaining a creative's ranking."""
    top_idx = np.argsort(np.abs(shap_row))[::-1][:3]
    reasons: List[str] = []
    for idx in top_idx:
        fname = feature_names[idx]
        val = float(shap_row[idx])
        direction = "boosted" if val >= 0 else "dampened"
        clean_name = fname.replace("_", " ")
        reasons.append(f"{clean_name} ({direction} by {val:+.3f})")

    return (
        f"**{row['artist_name']}** ({row['genre']}, {row['aspect_ratio']} {row['animation_type']}, "
        f"lang={row['language']}) ranked **#{rank_pos}** for **{row['market']} / {row['channel']} "
        f"({row['placement']})** with a predicted share-of-registrations of **{pred_score:.3f}**. "
        f"Key drivers: {'; '.join(reasons)}."
    )
