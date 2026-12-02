"""Synthetic Spotify-style content marketing data & counterfactual simulator."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from spotify_prerank.creative_generator import (
    MARKET_PRIMARY_LANGUAGE,
    generate_campaign_candidate_slate,
    generate_template_catalog,
)


GENRE_MARKET_AFFINITY: Dict[Tuple[str, str], float] = {
    ("Latin", "MX"): 0.45,
    ("Latin", "BR"): 0.35,
    ("Latin", "US"): 0.25,
    ("K-Pop", "JP"): 0.45,
    ("K-Pop", "US"): 0.20,
    ("Pop", "US"): 0.25,
    ("Pop", "GB"): 0.30,
    ("Electronic", "DE"): 0.40,
    ("Electronic", "GB"): 0.25,
    ("Hip-Hop", "US"): 0.35,
    ("Hip-Hop", "DE"): 0.20,
    ("Indie", "GB"): 0.30,
    ("Rock", "DE"): 0.25,
    ("R&B", "US"): 0.25,
}

CHANNEL_BASE_CPC: Dict[str, float] = {
    "Facebook": 0.48,
    "Google_UAC": 0.42,
    "TikTok": 0.36,
}

BUDGET_TIER_USD: Dict[str, Tuple[float, float]] = {
    "Low": (400.0, 900.0),
    "Medium": (1000.0, 2500.0),
    "High": (2600.0, 6000.0),
}


def generate_artists(cfg: Dict[str, Any], seed: int | None = None) -> pd.DataFrame:
    """Generate artist metadata with genre-clustered similarity graph embeddings."""
    rng = np.random.default_rng(seed if seed is not None else cfg["seed"])
    n_artists = int(cfg["simulation"]["n_artists"])
    emb_dim = int(cfg["simulation"]["artist_embedding_dim"])
    genres = cfg["genres"]
    markets = cfg["markets"]

    # Genre centroids in similarity graph space
    genre_centroids = {g: rng.normal(0.0, 1.0, size=emb_dim) for g in genres}

    rows: List[Dict[str, Any]] = []
    for i in range(n_artists):
        genre = genres[i % len(genres)]
        popularity = float(np.clip(rng.beta(2.2, 2.5) * 100.0, 5.0, 99.0))
        is_cold_start = bool(rng.random() < 0.15)

        vec = genre_centroids[genre] + rng.normal(0.0, 0.35, size=emb_dim)
        # High-converting "anchor" signal correlated with latent quality
        latent_quality = float(rng.normal(0.0, 0.25))
        vec[0] += latent_quality * 1.2
        norm = np.linalg.norm(vec)
        vec = vec / (norm if norm > 0 else 1.0)

        market_presence = {
            m: float(np.clip(0.35 + 0.55 * rng.random() + GENRE_MARKET_AFFINITY.get((genre, m), 0.0), 0.1, 1.0))
            for m in markets
        }

        rows.append(
            {
                "artist_id": f"ART_{i:04d}",
                "artist_name": f"Artist_{i:03d}_{genre}",
                "genre": genre,
                "popularity": popularity,
                "is_cold_start": is_cold_start,
                "latent_quality": latent_quality,
                "market_presence": market_presence,
                "artist_embedding": vec.astype(np.float32),
            }
        )

    return pd.DataFrame(rows)


def generate_campaigns(cfg: Dict[str, Any], seed: int | None = None) -> pd.DataFrame:
    """Generate daily paid marketing campaigns across markets, channels, OS, and placements."""
    rng = np.random.default_rng((seed if seed is not None else cfg["seed"]) + 101)
    n_days = int(cfg["simulation"]["n_days"])
    n_per_day = int(cfg["simulation"]["n_campaigns_per_day"])
    holdout_frac = float(cfg["simulation"]["experimental_holdout_fraction"])

    rows: List[Dict[str, Any]] = []
    cid = 0
    for day in range(n_days):
        for _ in range(n_per_day):
            market = str(rng.choice(cfg["markets"]))
            channel = str(rng.choice(cfg["channels"]))
            os_name = str(rng.choice(cfg["operating_systems"]))
            if channel == "TikTok":
                placement = str(rng.choice(["Reels", "Feed"]))
            elif channel == "Google_UAC":
                placement = str(rng.choice(["Search", "Feed"]))
            else:
                placement = str(rng.choice(["Feed", "Stories", "Reels"]))

            budget_tier = str(rng.choice(cfg["budget_tiers"], p=[0.35, 0.45, 0.20]))
            low_b, high_b = BUDGET_TIER_USD[budget_tier]
            budget_usd = float(rng.uniform(low_b, high_b))

            rows.append(
                {
                    "campaign_id": f"CMP_{cid:05d}",
                    "day": int(day),
                    "market": market,
                    "channel": channel,
                    "os": os_name,
                    "placement": placement,
                    "budget_tier": budget_tier,
                    "budget_usd": round(budget_usd, 2),
                    "is_experimental_holdout": bool(rng.random() < holdout_frac),
                }
            )
            cid += 1

    return pd.DataFrame(rows)


def compute_true_latent_rates(
    slate_df: pd.DataFrame,
    artists_lookup: Dict[str, Dict[str, Any]],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ground-truth latent CTR and registration conversion rate per creative variant.

    Encodes rich context-dependent interactions (market x genre, placement x aspect_ratio,
    channel x animation, language match, and non-linear popularity effects) that a fixed
    1/3 heuristic cannot capture, while XGBoost can learn them.
    """
    n = len(slate_df)
    ctr_logit = np.full(n, -3.45, dtype=np.float64)  # ~3.1% baseline CTR
    cvr_logit = np.full(n, -2.30, dtype=np.float64)  # ~9.1% click-to-reg CVR

    markets = slate_df["market"].values
    channels = slate_df["channel"].values
    oses = slate_df["os"].values
    placements = slate_df["placement"].values
    genres = slate_df["genre"].values
    pop = slate_df["popularity"].values / 100.0
    ars = slate_df["aspect_ratio"].values
    anims = slate_df["animation_type"].values
    themes = slate_df["theme"].values
    styles = slate_df["visual_style"].values
    langs = slate_df["language"].values
    days = slate_df["day"].values
    artist_ids = slate_df["artist_id"].values
    budget_tiers = slate_df["budget_tier"].values

    for i in range(n):
        art = artists_lookup[artist_ids[i]]
        m = markets[i]
        g = genres[i]
        ch = channels[i]
        pl = placements[i]
        os_n = oses[i]
        ar = ars[i]
        anim = anims[i]
        lang = langs[i]

        # Market-specific genre & presence affinity
        m_aff = GENRE_MARKET_AFFINITY.get((g, m), 0.0)
        m_pres = art["market_presence"].get(m, 0.5)
        l_qual = art["latent_quality"]

        # Popularity helps more in High budget / Broad Feed, less in niche placements
        pop_weight = 0.45 if budget_tiers[i] == "High" else 0.18
        ctr_logit[i] += pop_weight * (pop[i] - 0.5) + 0.55 * m_aff + 0.35 * (m_pres - 0.5) + 0.45 * l_qual
        cvr_logit[i] += 0.25 * (pop[i] - 0.5) + 0.70 * m_aff + 0.45 * (m_pres - 0.5) + 0.65 * l_qual

        # Format x Placement x Channel interaction (critical for creative pre-ranking!)
        if pl in ("Reels", "Stories") and ar == "9:16":
            ctr_logit[i] += 0.38
            cvr_logit[i] += 0.22
        elif pl == "Feed" and ar in ("1:1", "4:5"):
            ctr_logit[i] += 0.25
            cvr_logit[i] += 0.15
        elif pl in ("Reels", "Stories") and ar == "16:9":
            ctr_logit[i] -= 0.30

        if ch == "TikTok" and anim in ("Motion Cover", "Kinetic Text"):
            ctr_logit[i] += 0.30
            cvr_logit[i] += 0.18
        if os_n == "iOS" and styles[i] in ("Minimalist", "Editorial"):
            cvr_logit[i] += 0.20
        elif os_n == "Android" and styles[i] in ("High Contrast", "Neon Duotone"):
            cvr_logit[i] += 0.18

        if themes[i] == "New Release" and pop[i] > 0.65:
            ctr_logit[i] += 0.18
        elif themes[i] == "Mood Playlist" and pop[i] <= 0.65:
            cvr_logit[i] += 0.20

        # Language localization boost
        primary_lang = MARKET_PRIMARY_LANGUAGE.get(m, "en")
        if lang == primary_lang:
            ctr_logit[i] += 0.28
            cvr_logit[i] += 0.32
        elif lang != "en":
            ctr_logit[i] -= 0.25
            cvr_logit[i] -= 0.28

        # Subtle seasonal / market drift over 60 days
        ctr_logit[i] += 0.08 * np.sin(2 * np.pi * days[i] / 30.0)

    true_ctr = 1.0 / (1.0 + np.exp(-ctr_logit))
    true_cvr = 1.0 / (1.0 + np.exp(-cvr_logit))
    # Add small irreducible noise
    true_ctr = np.clip(true_ctr * rng.normal(1.0, 0.04, size=n), 0.005, 0.25)
    true_cvr = np.clip(true_cvr * rng.normal(1.0, 0.04, size=n), 0.01, 0.40)
    return true_ctr, true_cvr


def simulate_campaign_execution(
    selected_slate: pd.DataFrame,
    artists_lookup: Dict[str, Dict[str, Any]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate ad platform auction execution for the top-K selected creatives in a campaign.

    Computes impressions, clicks, spend_usd, registrations, sub_percentage,
    relative_cps_ratio, ctr, and cpr.
    """
    df = selected_slate.copy()
    true_ctr, true_cvr = compute_true_latent_rates(df, artists_lookup, rng)
    df["true_ctr"] = true_ctr
    df["true_cvr"] = true_cvr

    budget = float(df["budget_usd"].iloc[0])
    channel = str(df["channel"].iloc[0])
    base_cpc = CHANNEL_BASE_CPC.get(channel, 0.45)

    # Ad platform allocates more impressions to creatives with higher predicted engagement
    alloc_weights = true_ctr * 0.7 + true_cvr * 0.3
    alloc_weights = alloc_weights / alloc_weights.sum()

    spend_per_creative = budget * alloc_weights
    # Higher CTR lowers effective CPC in ad auctions
    eff_cpc = base_cpc * np.clip(0.032 / np.maximum(true_ctr, 0.005), 0.65, 1.45)
    expected_clicks = spend_per_creative / eff_cpc
    clicks = rng.poisson(np.maximum(expected_clicks, 1.0)).astype(int)
    impressions = np.maximum((clicks / np.maximum(true_ctr, 0.005)).astype(int), clicks + 10)
    registrations = rng.binomial(n=np.maximum(clicks, 1), p=np.clip(true_cvr, 0.0, 1.0)).astype(int)

    df["impressions"] = impressions
    df["clicks"] = clicks
    df["spend_usd"] = np.round(spend_per_creative, 2)
    df["registrations"] = registrations

    total_regs = max(int(registrations.sum()), 1)
    total_spend = max(float(spend_per_creative.sum()), 1.0)
    campaign_cpr = total_spend / total_regs

    df["sub_percentage"] = df["registrations"] / total_regs
    creative_cpr = df["spend_usd"] / np.maximum(df["registrations"], 0.5)
    df["relative_cps_ratio"] = creative_cpr / max(campaign_cpr, 1e-6)
    df["ctr"] = df["clicks"] / np.maximum(df["impressions"], 1)
    df["cpr"] = df["spend_usd"] / np.maximum(df["registrations"], 0.5)
    return df


def generate_full_dataset(
    cfg: Dict[str, Any],
    seed: int | None = None,
) -> Dict[str, pd.DataFrame]:
    """Generate artists, templates, campaigns, and 60 days of campaign logs.

    Non-holdout campaigns use the Stage 1 heuristic for historical logging (creating
    realistic observational selection bias). Experimental holdout campaigns (20%)
    use uniform random selection for unbiased causal uplift & Double ML validation.
    """
    base_seed = seed if seed is not None else int(cfg["seed"])
    rng = np.random.default_rng(base_seed)

    artists_df = generate_artists(cfg, seed=base_seed)
    templates_df = generate_template_catalog(cfg, seed=base_seed + 1)
    campaigns_df = generate_campaigns(cfg, seed=base_seed + 2)

    artists_lookup = artists_df.set_index("artist_id").to_dict(orient="index")
    top_k = int(cfg["simulation"]["top_k_select"])

    # Track rolling artist share-of-registrations for the historical heuristic
    artist_hist_regs: Dict[str, List[float]] = {aid: [0.10] for aid in artists_df["artist_id"]}

    all_logs: List[pd.DataFrame] = []
    candidate_slates: Dict[str, pd.DataFrame] = {}

    for idx, camp in campaigns_df.iterrows():
        slate = generate_campaign_candidate_slate(
            camp,
            artists_df=artists_df,
            templates_df=templates_df,
            n_artists=24,
            n_templates=10,
            seed=base_seed + 1000 + int(idx),
        )

        # Attach rolling prior share-of-registrations observed before today
        slate["hist_sub_pct_prior"] = [
            float(np.mean(artist_hist_regs[aid][-14:])) for aid in slate["artist_id"]
        ]

        if bool(camp["is_experimental_holdout"]):
            # Randomized exploration slice
            selected = slate.sample(n=min(top_k, len(slate)), random_state=int(rng.integers(0, 1_000_000)))
            policy_name = "random_holdout"
        else:
            # Stage 1 Heuristic: 1/3 popularity + 1/3 hist_sub_pct + 1/3 genre diversity bonus
            pop_norm = slate["popularity"] / 100.0
            hist_norm = slate["hist_sub_pct_prior"] / max(slate["hist_sub_pct_prior"].max(), 1e-6)
            genre_counts = slate["genre"].map(slate["genre"].value_counts())
            div_norm = 1.0 / np.maximum(genre_counts, 1.0)
            div_norm = div_norm / max(div_norm.max(), 1e-6)
            score = (pop_norm + hist_norm + div_norm) / 3.0 + rng.normal(0.0, 0.03, size=len(slate))
            slate = slate.assign(_h_score=score).sort_values("_h_score", ascending=False)
            selected = slate.head(top_k).drop(columns=["_h_score"])
            policy_name = "heuristic_logged"

        executed = simulate_campaign_execution(selected, artists_lookup, rng)
        executed["logged_policy"] = policy_name
        all_logs.append(executed)

        # Store candidate slates for test/eval period (days >= 40) for counterfactual policy comparison
        if int(camp["day"]) >= 40:
            candidate_slates[str(camp["campaign_id"])] = slate.drop(
                columns=[c for c in ["_h_score"] if c in slate.columns]
            )

        # Update rolling history
        for _, row in executed.iterrows():
            artist_hist_regs[row["artist_id"]].append(float(row["sub_percentage"]))

    logs_df = pd.concat(all_logs, ignore_index=True)

    return {
        "artists": artists_df,
        "templates": templates_df,
        "campaigns": campaigns_df,
        "logs": logs_df,
        "eval_candidate_slates": candidate_slates,
    }


def evaluate_policy_on_slates(
    candidate_slates: Dict[str, pd.DataFrame],
    rank_fn: Callable[[pd.DataFrame], pd.DataFrame],
    artists_df: pd.DataFrame,
    top_k: int = 8,
    seed: int = 999,
) -> pd.DataFrame:
    """Counterfactually evaluate any pre-ranking policy on held-out campaign slates.

    Returns campaign-level aggregated metrics (spend, registrations, clicks, impressions,
    CPR, CTR) for paired statistical testing.
    """
    rng = np.random.default_rng(seed)
    artists_lookup = artists_df.set_index("artist_id").to_dict(orient="index")
    campaign_results: List[Dict[str, Any]] = []

    for cid in sorted(candidate_slates.keys()):
        slate = candidate_slates[cid].copy()
        ranked = rank_fn(slate)
        selected = ranked.head(top_k)
        executed = simulate_campaign_execution(selected, artists_lookup, rng)

        total_spend = float(executed["spend_usd"].sum())
        total_regs = int(executed["registrations"].sum())
        total_clicks = int(executed["clicks"].sum())
        total_impr = int(executed["impressions"].sum())

        campaign_results.append(
            {
                "campaign_id": cid,
                "day": int(selected["day"].iloc[0]),
                "market": str(selected["market"].iloc[0]),
                "channel": str(selected["channel"].iloc[0]),
                "os": str(selected["os"].iloc[0]),
                "placement": str(selected["placement"].iloc[0]),
                "budget_tier": str(selected["budget_tier"].iloc[0]),
                "spend_usd": total_spend,
                "registrations": total_regs,
                "clicks": total_clicks,
                "impressions": total_impr,
                "cpr": total_spend / max(total_regs, 1),
                "ctr": total_clicks / max(total_impr, 1),
                "unique_genres": int(selected["genre"].nunique()),
                "unique_artists": int(selected["artist_id"].nunique()),
            }
        )

    return pd.DataFrame(campaign_results)
