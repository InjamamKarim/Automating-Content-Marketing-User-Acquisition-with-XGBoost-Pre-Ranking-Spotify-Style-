"""Tests for creative variant generation and synthetic Spotify-style data generator."""

from spotify_prerank.config import load_config
from spotify_prerank.creative_generator import generate_campaign_candidate_slate, generate_template_catalog
from spotify_prerank.data_generator import generate_artists, generate_campaigns, generate_full_dataset


def test_template_catalog_and_embeddings():
    cfg = load_config()
    templates = generate_template_catalog(cfg)
    assert len(templates) == 4 * 4 * 4 * 3 * 5  # 960 combinatorial templates
    assert "template_embedding" in templates.columns
    assert templates["template_embedding"].iloc[0].shape == (cfg["simulation"]["template_embedding_dim"],)


def test_campaign_candidate_slate_bottleneck():
    cfg = load_config()
    artists = generate_artists(cfg)
    templates = generate_template_catalog(cfg)
    campaigns = generate_campaigns(cfg)
    slate = generate_campaign_candidate_slate(campaigns.iloc[0], artists, templates, n_artists=24, n_templates=10)
    assert len(slate) == 240
    assert slate["creative_id"].nunique() == 240


def test_full_dataset_has_holdout_and_logs():
    cfg = load_config()
    cfg["simulation"]["n_days"] = 20
    cfg["simulation"]["n_campaigns_per_day"] = 3
    ds = generate_full_dataset(cfg)
    assert len(ds["campaigns"]) == 60
    assert ds["logs"]["logged_policy"].isin(["heuristic_logged", "random_holdout"]).all()
    assert ds["logs"]["sub_percentage"].between(0.0, 1.0).all()
