"""4-layer feature engineering with cold-start similarity imputation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from spotify_prerank.creative_generator import MARKET_PRIMARY_LANGUAGE


CATEGORICAL_COLS: List[str] = [
    "genre",
    "market",
    "channel",
    "os",
    "placement",
    "budget_tier",
    "aspect_ratio",
    "theme",
    "visual_style",
    "animation_type",
    "language",
]

NUMERIC_COLS: List[str] = [
    "popularity",
    "is_cold_start",
    "market_presence_score",
    "budget_usd",
    "is_localized_language",
    "artist_sim_to_top_converters",
    "template_sim_to_top_templates",
    "hist_sub_pct_7d",
    "hist_sub_pct_14d",
    "hist_sub_pct_30d",
    "hist_ctr_14d",
    "hist_relative_cps_14d",
]


class FeatureBuilder:
    """Builds tabular features across Artist, Campaign, Template, and Historical layers.

    Strict temporal hygiene: historical stats are computed from logs prior to a cutoff
    or lagged per day, and cold-start artists/templates are imputed using cosine
    similarity to top-performing anchors in the same market/channel.
    """

    def __init__(self) -> None:
        self.feature_columns_: List[str] = []
        self.market_top_artist_embs_: Dict[str, np.ndarray] = {}
        self.channel_top_template_embs_: Dict[str, np.ndarray] = {}
        self.artist_stats_: Dict[str, Dict[str, float]] = {}
        self.template_stats_: Dict[str, Dict[str, float]] = {}
        self.artists_presence_: Dict[str, Dict[str, float]] = {}
        self.global_prior_sub_pct_: float = 0.125
        self.global_prior_ctr_: float = 0.032
        self.global_prior_cps_: float = 1.0

    def fit(
        self,
        logs_df: pd.DataFrame,
        artists_df: pd.DataFrame,
        templates_df: pd.DataFrame,
        max_day: Optional[int] = None,
    ) -> "FeatureBuilder":
        """Fit historical statistics, similarity anchors, and one-hot schema."""
        hist = logs_df if max_day is None else logs_df[logs_df["day"] <= max_day]
        if len(hist) == 0:
            hist = logs_df

        self.global_prior_sub_pct_ = float(hist["sub_percentage"].mean())
        self.global_prior_ctr_ = float(hist["ctr"].mean())
        self.global_prior_cps_ = float(hist["relative_cps_ratio"].mean())

        self.artists_presence_ = dict(
            zip(artists_df["artist_id"], artists_df["market_presence"])
        )

        # Artist historical stats (for serving & cold-start anchor selection)
        max_h_day = int(hist["day"].max())
        for aid, grp in hist.groupby("artist_id"):
            g7 = grp[grp["day"] >= max_h_day - 6]
            g14 = grp[grp["day"] >= max_h_day - 13]
            g30 = grp[grp["day"] >= max_h_day - 29]
            self.artist_stats_[str(aid)] = {
                "sub_7d": float(g7["sub_percentage"].mean()) if len(g7) else self.global_prior_sub_pct_,
                "sub_14d": float(g14["sub_percentage"].mean()) if len(g14) else self.global_prior_sub_pct_,
                "sub_30d": float(g30["sub_percentage"].mean()) if len(g30) else self.global_prior_sub_pct_,
                "ctr_14d": float(g14["ctr"].mean()) if len(g14) else self.global_prior_ctr_,
                "cps_14d": float(g14["relative_cps_ratio"].mean()) if len(g14) else self.global_prior_cps_,
            }

        # Template historical stats
        for tid, grp in hist.groupby("template_id"):
            g14 = grp[grp["day"] >= max_h_day - 13]
            self.template_stats_[str(tid)] = {
                "sub_14d": float(g14["sub_percentage"].mean()) if len(g14) else self.global_prior_sub_pct_,
            }

        # Top-converting artist embedding centroid per market (cold-start knowledge graph)
        art_emb_map = dict(zip(artists_df["artist_id"], artists_df["artist_embedding"]))
        for market, m_grp in hist.groupby("market"):
            top_aids = (
                m_grp.groupby("artist_id")["sub_percentage"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .index
            )
            embs = np.stack([art_emb_map[a] for a in top_aids if a in art_emb_map])
            centroid = embs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            self.market_top_artist_embs_[str(market)] = centroid / (norm if norm > 0 else 1.0)

        # Top-converting template embedding centroid per channel (CLIP-style cold-start)
        tpl_emb_map = dict(zip(templates_df["template_id"], templates_df["template_embedding"]))
        for channel, c_grp in hist.groupby("channel"):
            top_tids = (
                c_grp.groupby("template_id")["sub_percentage"]
                .mean()
                .sort_values(ascending=False)
                .head(15)
                .index
            )
            embs = np.stack([tpl_emb_map[t] for t in top_tids if t in tpl_emb_map])
            centroid = embs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            self.channel_top_template_embs_[str(channel)] = centroid / (norm if norm > 0 else 1.0)

        # Establish deterministic one-hot feature schema
        sample_feats = self._build_raw_features(hist.head(50))
        encoded = pd.get_dummies(sample_feats, columns=CATEGORICAL_COLS, dtype=float)
        # Ensure all categories from artists/templates/campaigns are represented
        all_cats_df = self._build_raw_features(hist)
        full_encoded = pd.get_dummies(all_cats_df, columns=CATEGORICAL_COLS, dtype=float)
        self.feature_columns_ = sorted(full_encoded.columns.tolist())
        _ = encoded  # unused
        return self

    def _compute_similarities(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Compute cosine similarity to market top-converting artists and channel top templates."""
        n = len(df)
        art_sims = np.zeros(n, dtype=np.float32)
        tpl_sims = np.zeros(n, dtype=np.float32)

        art_embs = df["artist_embedding"].values
        tpl_embs = df["template_embedding"].values
        markets = df["market"].values
        channels = df["channel"].values

        default_art = np.mean(list(self.market_top_artist_embs_.values()), axis=0)
        default_tpl = np.mean(list(self.channel_top_template_embs_.values()), axis=0)

        for i in range(n):
            a_anchor = self.market_top_artist_embs_.get(str(markets[i]), default_art)
            t_anchor = self.channel_top_template_embs_.get(str(channels[i]), default_tpl)
            art_sims[i] = float(np.dot(art_embs[i], a_anchor))
            tpl_sims[i] = float(np.dot(tpl_embs[i], t_anchor))

        return art_sims, tpl_sims

    def _build_raw_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assemble the 4-layer feature table before one-hot encoding."""
        art_sims, tpl_sims = self._compute_similarities(df)

        market_pres = [
            float(self.artists_presence_.get(str(aid), {}).get(str(mkt), 0.5))
            for aid, mkt in zip(df["artist_id"], df["market"])
        ]
        is_loc = [
            1.0 if MARKET_PRIMARY_LANGUAGE.get(str(mkt), "en") == str(lang) else 0.0
            for mkt, lang in zip(df["market"], df["language"])
        ]

        # Historical stats with cold-start similarity fallback
        sub_7d, sub_14d, sub_30d, ctr_14d, cps_14d = [], [], [], [], []
        for idx, aid in enumerate(df["artist_id"]):
            st = self.artist_stats_.get(str(aid))
            if st is None or bool(df["is_cold_start"].iloc[idx]):
                # Cold-start imputation: scale global prior by similarity to top converters
                sim_boost = 1.0 + 0.35 * float(art_sims[idx])
                sub_7d.append(self.global_prior_sub_pct_ * sim_boost)
                sub_14d.append(self.global_prior_sub_pct_ * sim_boost)
                sub_30d.append(self.global_prior_sub_pct_ * sim_boost)
                ctr_14d.append(self.global_prior_ctr_ * sim_boost)
                cps_14d.append(self.global_prior_cps_ / max(sim_boost, 0.5))
            else:
                sub_7d.append(st["sub_7d"])
                sub_14d.append(st["sub_14d"])
                sub_30d.append(st["sub_30d"])
                ctr_14d.append(st["ctr_14d"])
                cps_14d.append(st["cps_14d"])

        out = pd.DataFrame(
            {
                "popularity": df["popularity"].astype(float).values,
                "is_cold_start": df["is_cold_start"].astype(float).values,
                "market_presence_score": market_pres,
                "budget_usd": df["budget_usd"].astype(float).values,
                "is_localized_language": is_loc,
                "artist_sim_to_top_converters": art_sims,
                "template_sim_to_top_templates": tpl_sims,
                "hist_sub_pct_7d": sub_7d,
                "hist_sub_pct_14d": sub_14d,
                "hist_sub_pct_30d": sub_30d,
                "hist_ctr_14d": ctr_14d,
                "hist_relative_cps_14d": cps_14d,
            },
            index=df.index,
        )

        for col in CATEGORICAL_COLS:
            out[col] = df[col].astype(str).values

        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform campaign-artist-template rows into aligned numeric feature matrix."""
        if not self.feature_columns_:
            raise RuntimeError("FeatureBuilder must be fitted before calling transform().")
        raw = self._build_raw_features(df)
        encoded = pd.get_dummies(raw, columns=CATEGORICAL_COLS, dtype=float)
        # Align to fitted schema
        for col in self.feature_columns_:
            if col not in encoded.columns:
                encoded[col] = 0.0
        return encoded[self.feature_columns_]
