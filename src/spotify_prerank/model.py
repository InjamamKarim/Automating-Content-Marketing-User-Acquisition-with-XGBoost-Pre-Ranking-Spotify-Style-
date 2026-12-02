"""XGBoost Pre-Ranking model with Optuna TPE tuning, multi-window ensemble, and API fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from spotify_prerank.features import FeatureBuilder
from spotify_prerank.heuristic import HeuristicPreRanker, apply_diversity_constraint

optuna.logging.set_verbosity(optuna.logging.WARNING)


class XGBoostPreRanker:
    """Stage 2 & 3 ML Pre-Ranker: multi-window XGBoost regression ensemble.

    Predicts continuous share-of-registrations (`sub_percentage`), averages predictions
    across rolling lookback windows (7d, 14d, 30d), applies post-ranking genre
    diversity constraints, and supports yesterday's-ranking fallback on API outages.
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        target_col: str = "sub_percentage",
    ) -> None:
        self.cfg = cfg
        self.target_col = target_col
        self.m_cfg = cfg["model"]
        self.s_cfg = cfg["simulation"]

        self.feature_builder = FeatureBuilder()
        self.models: Dict[int, xgb.XGBRegressor] = {}
        self.best_params_: Dict[str, Any] = {}
        self.fallback_cache_: Dict[str, pd.DataFrame] = {}
        self.fallback_heuristic = HeuristicPreRanker(
            top_k=int(self.s_cfg["top_k_select"]),
            max_per_genre=int(self.s_cfg["max_artists_per_genre"]),
        )

    def tune_hyperparameters(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        n_trials: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Tune shallow XGBoost hyperparameters using Optuna TPE sampler."""
        trials = int(n_trials if n_trials is not None else self.m_cfg["optuna_trials"])
        depth_low, depth_high = self.m_cfg["max_depth_range"]
        lr_low, lr_high = self.m_cfg["learning_rate_range"]
        sub_low, sub_high = self.m_cfg["subsample_range"]
        col_low, col_high = self.m_cfg["colsample_bytree_range"]
        nest_low, nest_high = self.m_cfg["n_estimators_range"]
        objective = str(self.m_cfg.get("objective", "reg:squarederror"))
        seed = int(self.cfg["seed"])

        def _objective(trial: optuna.Trial) -> float:
            params = {
                "objective": objective,
                "max_depth": trial.suggest_int("max_depth", int(depth_low), int(depth_high)),
                "learning_rate": trial.suggest_float("learning_rate", float(lr_low), float(lr_high), log=True),
                "subsample": trial.suggest_float("subsample", float(sub_low), float(sub_high)),
                "colsample_bytree": trial.suggest_float("colsample_bytree", float(col_low), float(col_high)),
                "n_estimators": trial.suggest_int("n_estimators", int(nest_low), int(nest_high)),
                "min_child_weight": trial.suggest_int("min_child_weight", 2, 15),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                "random_state": seed,
                "n_jobs": 2,
                "tree_method": "hist",
            }
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train, verbose=False)
            preds = model.predict(X_val)
            return float(mean_absolute_error(y_val, preds))

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(_objective, n_trials=trials)

        best = dict(study.best_params)
        best.update(
            {
                "objective": objective,
                "random_state": seed,
                "n_jobs": 2,
                "tree_method": "hist",
            }
        )
        self.best_params_ = best
        return best

    def fit(
        self,
        logs_df: pd.DataFrame,
        artists_df: pd.DataFrame,
        templates_df: pd.DataFrame,
        train_end_day: int = 39,
        tune: bool = True,
        n_trials: Optional[int] = None,
    ) -> "XGBoostPreRanker":
        """Fit multi-window (7d, 14d, 30d) XGBoost ensemble up to `train_end_day`."""
        train_logs = logs_df[logs_df["day"] <= train_end_day].copy()
        self.feature_builder.fit(
            train_logs,
            artists_df=artists_df,
            templates_df=templates_df,
            max_day=train_end_day,
        )

        # Temporal validation split for Optuna tuning (last 6 days of training window)
        val_cutoff = max(int(train_logs["day"].min()) + 5, train_end_day - 6)
        tr_sub = train_logs[train_logs["day"] <= val_cutoff]
        va_sub = train_logs[train_logs["day"] > val_cutoff]
        if len(va_sub) == 0:
            tr_sub = train_logs.iloc[: int(len(train_logs) * 0.8)]
            va_sub = train_logs.iloc[int(len(train_logs) * 0.8) :]

        X_tr = self.feature_builder.transform(tr_sub)
        y_tr = tr_sub[self.target_col].values.astype(np.float32)
        X_va = self.feature_builder.transform(va_sub)
        y_va = va_sub[self.target_col].values.astype(np.float32)

        if tune or not self.best_params_:
            self.tune_hyperparameters(X_tr, y_tr, X_va, y_va, n_trials=n_trials)

        # Train one model per rolling lookback window
        self.models = {}
        for window in self.m_cfg["lookback_windows"]:
            w_int = int(window)
            w_start = train_end_day - w_int + 1
            w_df = train_logs[train_logs["day"] >= w_start]
            if len(w_df) < 50:
                w_df = train_logs

            X_w = self.feature_builder.transform(w_df)
            y_w = w_df[self.target_col].values.astype(np.float32)

            model = xgb.XGBRegressor(**self.best_params_)
            model.fit(X_w, y_w, verbose=False)
            self.models[w_int] = model

        return self

    def predict_scores(self, slate_df: pd.DataFrame) -> np.ndarray:
        """Predict ensemble-averaged share-of-registrations for candidate creatives."""
        if not self.models:
            raise RuntimeError("XGBoostPreRanker must be fitted before predict_scores().")
        X = self.feature_builder.transform(slate_df)
        preds = [model.predict(X) for model in self.models.values()]
        return np.mean(preds, axis=0)

    def predict_single_window(self, slate_df: pd.DataFrame, window: int) -> np.ndarray:
        """Predict using a specific lookback window model (e.g., 7, 14, or 30)."""
        X = self.feature_builder.transform(slate_df)
        return self.models[window].predict(X)

    def rank(
        self,
        slate_df: pd.DataFrame,
        api_available: bool = True,
        cache_key: Optional[str] = None,
    ) -> pd.DataFrame:
        """Rank candidate creatives, apply diversity constraint, and handle API outage fallback."""
        top_k = int(self.s_cfg["top_k_select"])
        max_per_genre = int(self.s_cfg["max_artists_per_genre"])
        key = cache_key or (
            f"{slate_df['market'].iloc[0]}_{slate_df['channel'].iloc[0]}_{slate_df['placement'].iloc[0]}"
        )

        if not api_available:
            if key in self.fallback_cache_:
                return self.fallback_cache_[key].copy()
            return self.fallback_heuristic.rank(slate_df)

        df = slate_df.copy()
        df["score"] = self.predict_scores(df)
        ranked = apply_diversity_constraint(
            df,
            top_k=top_k,
            max_per_genre=max_per_genre,
            score_col="score",
        )
        self.fallback_cache_[key] = ranked.copy()
        return ranked

    def save(self, path: str | Path) -> None:
        """Persist trained ensemble, feature builder, and fallback cache."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostPreRanker":
        """Load persisted XGBoostPreRanker from disk."""
        return joblib.load(Path(path))
