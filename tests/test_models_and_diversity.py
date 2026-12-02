"""Tests for Heuristic baseline, post-ranking diversity constraint, and XGBoostPreRanker."""

from spotify_prerank.config import load_config
from spotify_prerank.data_generator import generate_full_dataset
from spotify_prerank.heuristic import HeuristicPreRanker, apply_diversity_constraint
from spotify_prerank.model import XGBoostPreRanker


def test_diversity_constraint_caps_genre():
    cfg = load_config()
    cfg["simulation"]["n_days"] = 45
    cfg["simulation"]["n_campaigns_per_day"] = 2
    ds = generate_full_dataset(cfg)
    slate = next(iter(ds["eval_candidate_slates"].values())).copy()
    slate["score"] = slate["popularity"] / 100.0
    top8 = apply_diversity_constraint(slate, top_k=8, max_per_genre=2)
    assert len(top8) == 8
    assert top8["genre"].value_counts().max() <= 2


def test_xgboost_ensemble_fit_predict_and_fallback():
    cfg = load_config()
    cfg["simulation"]["n_days"] = 45
    cfg["simulation"]["n_campaigns_per_day"] = 2
    cfg["model"]["optuna_trials"] = 3
    ds = generate_full_dataset(cfg)

    ranker = XGBoostPreRanker(cfg)
    ranker.fit(ds["logs"], ds["artists"], ds["templates"], train_end_day=35, tune=True, n_trials=3)
    assert set(ranker.models.keys()) == {7, 14, 30}

    slate = next(iter(ds["eval_candidate_slates"].values()))
    ranked_live = ranker.rank(slate, api_available=True)
    ranked_fallback = ranker.rank(slate, api_available=False)
    assert len(ranked_live) == 8
    assert ranked_live["creative_id"].tolist() == ranked_fallback["creative_id"].tolist()

    heur = HeuristicPreRanker(top_k=8, max_per_genre=2)
    assert len(heur.rank(slate)) == 8
