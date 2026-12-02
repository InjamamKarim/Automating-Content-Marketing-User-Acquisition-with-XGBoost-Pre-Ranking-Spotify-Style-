"""Combinatorial creative ad variant generator and CLIP-style template embeddings."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List

import numpy as np
import pandas as pd


MARKET_PRIMARY_LANGUAGE: Dict[str, str] = {
    "US": "en",
    "GB": "en",
    "DE": "de",
    "BR": "pt",
    "JP": "ja",
    "MX": "es",
}


def generate_template_catalog(
    cfg: Dict[str, Any],
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate the combinatorial catalog of creative templates with CLIP-style embeddings.

    Templates are the Cartesian product of aspect_ratios x themes x visual_styles
    x animation_types x languages. Each template receives a deterministic L2-normalized
    embedding derived from its semantic attributes so unseen templates can generalize.
    """
    rng = np.random.default_rng(seed if seed is not None else cfg["seed"])
    c_cfg = cfg["creatives"]
    emb_dim = int(cfg["simulation"]["template_embedding_dim"])

    combos = list(
        itertools.product(
            c_cfg["aspect_ratios"],
            c_cfg["themes"],
            c_cfg["visual_styles"],
            c_cfg["animation_types"],
            c_cfg["languages"],
        )
    )

    # Create attribute-level basis vectors so similar templates share embedding geometry
    attr_vectors: Dict[tuple[str, str], np.ndarray] = {}
    for attr_name, values in [
        ("aspect_ratio", c_cfg["aspect_ratios"]),
        ("theme", c_cfg["themes"]),
        ("visual_style", c_cfg["visual_styles"]),
        ("animation_type", c_cfg["animation_types"]),
        ("language", c_cfg["languages"]),
    ]:
        for val in values:
            attr_vectors[(attr_name, val)] = rng.normal(0.0, 1.0, size=emb_dim)

    rows: List[Dict[str, Any]] = []
    for idx, (ar, theme, style, anim, lang) in enumerate(combos):
        vec = (
            attr_vectors[("aspect_ratio", ar)]
            + attr_vectors[("theme", theme)]
            + attr_vectors[("visual_style", style)]
            + attr_vectors[("animation_type", anim)]
            + attr_vectors[("language", lang)]
            + rng.normal(0.0, 0.15, size=emb_dim)
        )
        norm = np.linalg.norm(vec)
        vec = vec / (norm if norm > 0 else 1.0)

        rows.append(
            {
                "template_id": f"TPL_{idx:04d}",
                "aspect_ratio": ar,
                "theme": theme,
                "visual_style": style,
                "animation_type": anim,
                "language": lang,
                "template_embedding": vec.astype(np.float32),
            }
        )

    return pd.DataFrame(rows)


def generate_campaign_candidate_slate(
    campaign_row: pd.Series | Dict[str, Any],
    artists_df: pd.DataFrame,
    templates_df: pd.DataFrame,
    n_artists: int = 24,
    n_templates: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate hundreds of combinatorial (artist x template) ad variants for a campaign.

    Demonstrates the scalability bottleneck: ~240 variants per campaign vs. the 4-8
    creatives that ad platforms can optimize effectively.
    """
    rng = np.random.default_rng(seed)
    market = campaign_row["market"]
    primary_lang = MARKET_PRIMARY_LANGUAGE.get(market, "en")

    # Sample candidate artists (mix of market-relevant and broader catalog)
    sampled_artists = artists_df.sample(
        n=min(n_artists, len(artists_df)),
        random_state=int(rng.integers(0, 1_000_000)),
    )

    # Sample templates: prioritize local language + English, plus some cross-language variants
    local_mask = templates_df["language"].isin([primary_lang, "en"])
    local_tpls = templates_df[local_mask]
    other_tpls = templates_df[~local_mask]
    n_local = min(len(local_tpls), max(1, int(n_templates * 0.8)))
    n_other = min(len(other_tpls), n_templates - n_local)

    sampled_tpls = pd.concat(
        [
            local_tpls.sample(n=n_local, random_state=int(rng.integers(0, 1_000_000))),
            other_tpls.sample(n=n_other, random_state=int(rng.integers(0, 1_000_000))),
        ],
        ignore_index=True,
    )

    # Cartesian product of candidate artists x candidate templates
    a_cols = ["artist_id", "artist_name", "genre", "popularity", "is_cold_start", "artist_embedding"]
    t_cols = [
        "template_id",
        "aspect_ratio",
        "theme",
        "visual_style",
        "animation_type",
        "language",
        "template_embedding",
    ]

    a_sub = sampled_artists[a_cols].copy()
    t_sub = sampled_tpls[t_cols].copy()
    a_sub["_key"] = 1
    t_sub["_key"] = 1
    slate = a_sub.merge(t_sub, on="_key").drop(columns=["_key"])

    # Attach campaign context
    for col in [
        "campaign_id",
        "day",
        "market",
        "channel",
        "os",
        "placement",
        "budget_tier",
        "budget_usd",
        "is_experimental_holdout",
    ]:
        slate[col] = campaign_row[col]

    slate["creative_id"] = (
        slate["campaign_id"].astype(str)
        + "__"
        + slate["artist_id"].astype(str)
        + "__"
        + slate["template_id"].astype(str)
    )
    return slate.reset_index(drop=True)
