"""Interactive Streamlit Campaign Explorer & Executive Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from spotify_prerank.config import load_config
from spotify_prerank.data_generator import generate_full_dataset
from spotify_prerank.evaluation import compute_uplift_qini
from spotify_prerank.explainability import (
    compute_shap_explanations,
    generate_counterfactual_for_creative,
    generate_mindfuse_narrative,
)
from spotify_prerank.model import XGBoostPreRanker

st.set_page_config(
    page_title="Spotify-Style XGBoost Pre-Ranking Explorer",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data" / "generated"
MODELS_DIR = ROOT / "models"


@st.cache_resource
def load_artifacts():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    summary = json.loads((REPORTS_DIR / "results_summary.json").read_text(encoding="utf-8"))
    heur_df = pd.read_csv(REPORTS_DIR / "eval_heuristic.csv")
    ml_df = pd.read_csv(REPORTS_DIR / "eval_ml.csv")
    seq_df = pd.read_csv(REPORTS_DIR / "sequential_boundaries.csv")
    drift_df = pd.read_csv(REPORTS_DIR / "drift_report.csv")
    ranker = XGBoostPreRanker.load(MODELS_DIR / "xgb_prerank_ensemble.joblib")
    ds = generate_full_dataset(cfg)
    return cfg, summary, heur_df, ml_df, seq_df, drift_df, ranker, ds


st.title("Automated Content Marketing Pre-Ranking (Spotify-Style)")
st.caption("XGBoost Multi-Window Ensemble · Kubeflow Pipelines · Causal & XAI Validation")

if not (REPORTS_DIR / "results_summary.json").exists():
    st.warning("Run `python scripts/run_all.py` first to generate model artifacts and evaluation reports.")
    st.stop()

cfg, summary, heur_df, ml_df, seq_df, drift_df, ranker, ds = load_artifacts()
hyp = summary["hypothesis_test"]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Executive Narrative",
        "Campaign Explorer & XAI",
        "Statistical & Causal Lab",
        "Robustness & Drift Monitor",
    ]
)

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Relative CPR Change",
        f"{hyp['relative_cpr_change']*100:.2f}%",
        f"MDE -4.0% Exceeded: {hyp['mde_exceeded']}",
    )
    c2.metric(
        "Relative CTR Lift",
        f"+{hyp['relative_ctr_lift']*100:.2f}%",
        f"{hyp['heuristic_mean_ctr']*100:.2f}% → {hyp['ml_mean_ctr']*100:.2f}%",
    )
    c3.metric(
        "Wilcoxon p-value (CPR)",
        f"{hyp['cpr_wilcoxon_pval']:.2e}",
        f"n={hyp['n_campaigns']} campaigns",
    )
    c4.metric(
        "Registrations Saved",
        f"+{hyp['incremental_registrations_saved']}",
        f"Spend ${hyp['total_spend_usd']:,.0f}",
    )

    st.markdown((REPORTS_DIR / "executive_report.md").read_text(encoding="utf-8"))

with tab2:
    eval_slates = ds["eval_candidate_slates"]
    cid = st.selectbox("Select Evaluation Campaign", sorted(eval_slates.keys()))
    slate = eval_slates[cid].copy()
    ranked_top = ranker.rank(slate, api_available=True)

    st.subheader(
        f"Campaign {cid} — {slate['market'].iloc[0]} | {slate['channel'].iloc[0]} | "
        f"{slate['placement'].iloc[0]} ({slate['os'].iloc[0]})"
    )
    st.write(f"Candidate pool: **{len(slate)}** creative variants → Pre-ranked top-**{len(ranked_top)}** (max 2 per genre).")

    disp_cols = [
        "artist_name",
        "genre",
        "popularity",
        "aspect_ratio",
        "theme",
        "animation_type",
        "language",
        "score",
    ]
    st.dataframe(ranked_top[disp_cols].style.format({"popularity": "{:.1f}", "score": "{:.4f}"}), use_container_width=True)

    shap_res = compute_shap_explanations(ranker, ranked_top, window=14)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### SHAP Waterfall (Rank #1 Creative)")
        exp = shap.Explanation(
            values=shap_res["shap_values"][0],
            base_values=shap_res["base_value"],
            data=shap_res["X"].iloc[0].values,
            feature_names=shap_res["X"].columns.tolist(),
        )
        fig, _ = plt.subplots(figsize=(7, 4.5))
        shap.plots.waterfall(exp, max_display=10, show=False)
        st.pyplot(fig, clear_figure=True)

    with col_b:
        st.markdown("#### MindFuse Plain-Language Narrative")
        narrative = generate_mindfuse_narrative(
            ranked_top.iloc[0],
            shap_res["X"].columns.tolist(),
            shap_res["shap_values"][0],
            float(ranked_top["score"].iloc[0]),
            rank_pos=1,
        )
        st.info(narrative)

        st.markdown("#### DiCE-Style Counterfactual (Non-Selected Candidate)")
        scores_all = ranker.predict_scores(slate)
        mid_idx = int(np.argsort(scores_all)[len(scores_all) // 2])
        cf = generate_counterfactual_for_creative(ranker, slate, creative_idx=mid_idx, top_k=8)
        st.warning(cf["counterfactual_text"])

with tab3:
    col_l, col_r = st.columns(2)
    with col_l:
        daily = (
            heur_df.groupby("day", as_index=False)[["cpr", "ctr"]]
            .mean()
            .merge(ml_df.groupby("day", as_index=False)[["cpr", "ctr"]].mean(), on="day", suffixes=("_Heuristic", "_XGBoost"))
        )
        fig_cpr = go.Figure()
        fig_cpr.add_trace(go.Scatter(x=daily["day"], y=daily["cpr_Heuristic"], name="Heuristic CPR", mode="lines+markers"))
        fig_cpr.add_trace(go.Scatter(x=daily["day"], y=daily["cpr_XGBoost"], name="XGBoost CPR", mode="lines+markers"))
        fig_cpr.update_layout(title="Daily Mean CPR: Heuristic vs. XGBoost", xaxis_title="Day", yaxis_title="CPR ($)")
        st.plotly_chart(fig_cpr, use_container_width=True)

    with col_r:
        merged = heur_df.merge(ml_df, on="campaign_id", suffixes=("_heur", "_ml"))
        merged["cpr_diff"] = merged["cpr_ml"] - merged["cpr_heur"]
        fig_diff = px.histogram(merged, x="cpr_diff", nbins=25, title="Paired Campaign CPR Difference (ML - Heuristic)")
        fig_diff.add_vline(x=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_diff, use_container_width=True)

    col_q, col_s = st.columns(2)
    with col_q:
        holdout_logs = ds["logs"][(ds["logs"]["is_experimental_holdout"]) & (ds["logs"]["day"] >= 20)].copy()
        q_res = compute_uplift_qini(holdout_logs, ranker.predict_scores(holdout_logs))
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(x=q_res["curve_x"], y=q_res["curve_y"], name=f"XGBoost (Qini AUC={q_res['qini_auc']:.3f})"))
        fig_q.add_trace(go.Scatter(x=[0, q_res["curve_x"][-1]], y=[0, q_res["curve_y"][-1]], name="Random Baseline", line=dict(dash="dash")))
        fig_q.update_layout(title="Qini Uplift Curve (Experimental Holdout)", xaxis_title="Targeted Population", yaxis_title="Incremental Gain")
        st.plotly_chart(fig_q, use_container_width=True)

    with col_s:
        st.markdown("#### O'Brien-Fleming Group Sequential Boundaries")
        st.dataframe(seq_df, use_container_width=True)
        st.markdown("#### Double ML Causal ATE (Experimental Holdout)")
        st.json(summary["double_ml"])

with tab4:
    st.markdown("#### Operational Resilience Checks")
    st.json(summary["robustness"])
    st.markdown("#### Feature Drift Monitor (PSI & KS Test on Top SHAP Features)")
    st.dataframe(drift_df, use_container_width=True)
