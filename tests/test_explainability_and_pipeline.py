"""Tests for SHAP, DiCE counterfactuals, Double ML, MindFuse, and Kubeflow compilation."""

from pathlib import Path
import numpy as np

from spotify_prerank.config import load_config
from spotify_prerank.data_generator import generate_full_dataset
from spotify_prerank.explainability import (
    compute_shap_explanations,
    estimate_double_ml_cate,
    generate_counterfactual_for_creative,
    generate_mindfuse_narrative,
)
from spotify_prerank.model import XGBoostPreRanker
from spotify_prerank.pipeline import compile_kubeflow_pipeline


def test_explainability_and_kubeflow_compile(tmp_path: Path):
    cfg = load_config()
    cfg["simulation"]["n_days"] = 45
    cfg["simulation"]["n_campaigns_per_day"] = 2
    cfg["model"]["optuna_trials"] = 2
    ds = generate_full_dataset(cfg)

    ranker = XGBoostPreRanker(cfg)
    ranker.fit(ds["logs"], ds["artists"], ds["templates"], train_end_day=35, tune=True, n_trials=2)

    slate = next(iter(ds["eval_candidate_slates"].values()))
    shap_res = compute_shap_explanations(ranker, slate)
    assert shap_res["shap_values"].shape[0] == len(slate)

    scores = ranker.predict_scores(slate)
    low_idx = int(np.argsort(scores)[len(scores) // 2])
    cf = generate_counterfactual_for_creative(ranker, slate, low_idx, top_k=8)
    assert "counterfactual_text" in cf

    narrative = generate_mindfuse_narrative(
        slate.iloc[0],
        shap_res["X"].columns.tolist(),
        shap_res["shap_values"][0],
        float(scores[0]),
        rank_pos=1,
    )
    assert "predicted share-of-registrations" in narrative

    holdout_logs = ds["logs"][ds["logs"]["is_experimental_holdout"]].copy()
    if len(holdout_logs) >= 15:
        dml = estimate_double_ml_cate(holdout_logs, ranker, n_splits=2)
        assert "ate_sub_percentage" in dml

    yaml_out = compile_kubeflow_pipeline(tmp_path / "pipeline.yaml")
    assert yaml_out.exists()
    assert yaml_out.stat().st_size > 100
