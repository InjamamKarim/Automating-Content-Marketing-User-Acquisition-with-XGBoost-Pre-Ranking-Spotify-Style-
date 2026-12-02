"""Stage 1 Heuristic Pre-Ranker & Post-Ranking Diversity Constraint."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def apply_diversity_constraint(
    ranked_df: pd.DataFrame,
    top_k: int = 8,
    max_per_genre: int = 2,
    score_col: str = "score",
) -> pd.DataFrame:
    """Apply slate-level genre diversity as a post-ranking constraint.

    Per Spotify's finding, diversity is handled as a post-ranking constraint
    (e.g., max 2 creatives per genre in a top-8 slate) rather than a model feature.
    Falls back to remaining highest-scoring items if strict cap cannot fill top_k.
    """
    ordered = ranked_df.sort_values(score_col, ascending=False).reset_index(drop=True)
    selected_indices: List[int] = []
    deferred_indices: List[int] = []
    genre_counts: dict[str, int] = {}

    for idx, row in ordered.iterrows():
        genre = str(row["genre"])
        if genre_counts.get(genre, 0) < max_per_genre:
            selected_indices.append(int(idx))
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
            if len(selected_indices) == top_k:
                break
        else:
            deferred_indices.append(int(idx))

    if len(selected_indices) < top_k:
        needed = top_k - len(selected_indices)
        selected_indices.extend(deferred_indices[:needed])

    return ordered.iloc[selected_indices].reset_index(drop=True)


class HeuristicPreRanker:
    """Stage 1 baseline: fixed 1/3 weights on popularity, historical share, and diversity."""

    def __init__(self, top_k: int = 8, max_per_genre: int = 2) -> None:
        self.top_k = top_k
        self.max_per_genre = max_per_genre

    def score(self, slate_df: pd.DataFrame) -> np.ndarray:
        """Compute fixed 1/3 weighted score for each candidate creative."""
        pop_norm = slate_df["popularity"].values / 100.0

        if "hist_sub_pct_prior" in slate_df.columns:
            hist_vals = slate_df["hist_sub_pct_prior"].values.astype(float)
        else:
            hist_vals = np.full(len(slate_df), 0.125, dtype=float)
        hist_norm = hist_vals / max(float(hist_vals.max()), 1e-6)

        genre_counts = slate_df["genre"].map(slate_df["genre"].value_counts()).values
        div_raw = 1.0 / np.maximum(genre_counts, 1.0)
        div_norm = div_raw / max(float(div_raw.max()), 1e-6)

        return (pop_norm + hist_norm + div_norm) / 3.0

    def rank(self, slate_df: pd.DataFrame) -> pd.DataFrame:
        """Rank candidate creatives and apply post-ranking diversity constraint."""
        df = slate_df.copy()
        df["score"] = self.score(df)
        return apply_diversity_constraint(
            df,
            top_k=self.top_k,
            max_per_genre=self.max_per_genre,
            score_col="score",
        )
