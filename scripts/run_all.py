"""End-to-end execution script: data, training, evaluation, XAI, robustness, and executive report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error

from spotify_prerank.config import load_config
from spotify_prerank.data_generator import evaluate_policy_on_slates, generate_full_dataset
from spotify_prerank.evaluation import (
    compute_power_analysis,
    compute_uplift_qini,
    obrien_fleming_sequential_check,
    paired_campaign_hypothesis_test,
)
from spotify_prerank.explainability import (
    compute_shap_explanations,
    estimate_double_ml_cate,
    generate_counterfactual_for_creative,
    generate_mindfuse_narrative,
)
from spotify_prerank.heuristic import HeuristicPreRanker
from spotify_prerank.model import XGBoostPreRanker
from spotify_prerank.pipeline import compile_kubeflow_pipeline
from spotify_prerank.robustness import (
    compute_drift_report,
    test_api_outage_fallback,
    test_idfa_att_sensitivity,
    test_template_cold_start,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "config.yaml")

    data_dir = root / "data" / "generated"
    models_dir = root / "models"
    reports_dir = root / "reports"
    figs_dir = reports_dir / "figures"
    for d in (data_dir, models_dir, reports_dir, figs_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Generating Spotify-style dataset & creative variants...")
    ds = generate_full_dataset(cfg)
    artists_df = ds["artists"]
    templates_df = ds["templates"]
    campaigns_df = ds["campaigns"]
    logs_df = ds["logs"]
    eval_slates = ds["eval_candidate_slates"]

    artists_df.to_pickle(data_dir / "artists.pkl")
    templates_df.to_pickle(data_dir / "templates.pkl")
    campaigns_df.to_pickle(data_dir / "campaigns.pkl")
    logs_df.to_pickle(data_dir / "logs.pkl")

    print(
        f"   Artists: {len(artists_df)}, Templates: {len(templates_df)}, "
        f"Campaigns: {len(campaigns_df)}, Eval Slates: {len(eval_slates)}"
    )

    print("2. Training XGBoost multi-window ensemble with Optuna TPE...")
    ranker = XGBoostPreRanker(cfg)
    ranker.fit(logs_df, artists_df, templates_df, train_end_day=39, tune=True)
    ranker.save(models_dir / "xgb_prerank_ensemble.joblib")
    print(f"   Best Optuna params: {ranker.best_params_}")

    # Model fit diagnostic: Share-of-Registrations MAE on test logs (days >= 40)
    test_logs = logs_df[logs_df["day"] >= 40].copy()
    test_preds = ranker.predict_scores(test_logs)
    sub_pct_mae = float(mean_absolute_error(test_logs["sub_percentage"], test_preds))

    print("3. Evaluating Stage 1 Heuristic vs. Stage 2/3 XGBoost Pre-Ranker...")
    heuristic = HeuristicPreRanker(
        top_k=int(cfg["simulation"]["top_k_select"]),
        max_per_genre=int(cfg["simulation"]["max_artists_per_genre"]),
    )
    heur_res = evaluate_policy_on_slates(eval_slates, heuristic.rank, artists_df, top_k=8, seed=1001)
    ml_res = evaluate_policy_on_slates(eval_slates, lambda s: ranker.rank(s, api_available=True), artists_df, top_k=8, seed=1001)

    heur_res.to_csv(reports_dir / "eval_heuristic.csv", index=False)
    ml_res.to_csv(reports_dir / "eval_ml.csv", index=False)

    print("4. Running statistical hypothesis tests, power analysis, sequential boundaries & Qini...")
    power_res = compute_power_analysis(
        baseline_cpr_mean=float(heur_res["cpr"].mean()),
        baseline_cpr_std=float((ml_res["cpr"] - heur_res["cpr"]).std(ddof=1)),
        target_rel_reduction=float(cfg["evaluation"]["target_relative_cpr_reduction"]),
        alpha=float(cfg["evaluation"]["alpha"]),
        power=float(cfg["evaluation"]["power"]),
    )
    hyp_res = paired_campaign_hypothesis_test(
        heur_res,
        ml_res,
        mde_rel_reduction=float(cfg["evaluation"]["mde_relative_cpr_reduction"]),
        n_bootstrap=int(cfg["evaluation"]["n_bootstrap"]),
        seed=int(cfg["seed"]),
    )
    seq_df = obrien_fleming_sequential_check(
        heur_res,
        ml_res,
        n_looks=int(cfg["evaluation"]["sequential_looks"]),
        alpha=float(cfg["evaluation"]["alpha"]),
    )
    seq_df.to_csv(reports_dir / "sequential_boundaries.csv", index=False)

    holdout_logs = logs_df[(logs_df["is_experimental_holdout"]) & (logs_df["day"] >= 20)].copy()
    holdout_scores = ranker.predict_scores(holdout_logs)
    qini_res = compute_uplift_qini(holdout_logs, holdout_scores)

    print("5. Running robustness checks & drift monitoring...")
    outage_res = test_api_outage_fallback(ranker, eval_slates, artists_df)
    idfa_res = test_idfa_att_sensitivity(ranker, eval_slates, artists_df, heur_res)
    cold_tpl_res = test_template_cold_start(cfg, logs_df, artists_df, templates_df, eval_slates)

    print("6. Running Explainable AI (SHAP, DiCE Counterfactual, Double ML, MindFuse)...")
    sample_cid = sorted(eval_slates.keys())[0]
    sample_slate = eval_slates[sample_cid]
    shap_res = compute_shap_explanations(ranker, sample_slate, window=14)
    top_shap_features = shap_res["global_importance"]["feature"].head(8).tolist()

    train_X = ranker.feature_builder.transform(logs_df[logs_df["day"] <= 39])
    serving_X = ranker.feature_builder.transform(test_logs)
    drift_df = compute_drift_report(
        train_X,
        serving_X,
        top_features=top_shap_features,
        psi_warn=float(cfg["drift"]["psi_warning_threshold"]),
        psi_alert=float(cfg["drift"]["psi_alert_threshold"]),
        ks_alpha=float(cfg["drift"]["ks_alpha"]),
    )
    drift_df.to_csv(reports_dir / "drift_report.csv", index=False)

    # Save SHAP global summary plot
    plt.figure(figsize=(9, 5))
    shap.summary_plot(shap_res["shap_values"], shap_res["X"], show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(figs_dir / "shap_summary.png", dpi=150)
    plt.close()

    # Save SHAP waterfall for top-ranked creative
    scores_sample = ranker.predict_scores(sample_slate)
    top_idx = int(np.argmax(scores_sample))
    low_idx = int(np.argsort(scores_sample)[len(scores_sample) // 2])
    exp = shap.Explanation(
        values=shap_res["shap_values"][top_idx],
        base_values=shap_res["base_value"],
        data=shap_res["X"].iloc[top_idx].values,
        feature_names=shap_res["X"].columns.tolist(),
    )
    plt.figure(figsize=(9, 5))
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(figs_dir / "shap_waterfall_top1.png", dpi=150)
    plt.close()

    cf_res = generate_counterfactual_for_creative(ranker, sample_slate, creative_idx=low_idx, top_k=8)
    dml_res = estimate_double_ml_cate(holdout_logs, ranker)
    mindfuse_text = generate_mindfuse_narrative(
        sample_slate.iloc[top_idx],
        shap_res["X"].columns.tolist(),
        shap_res["shap_values"][top_idx],
        float(scores_sample[top_idx]),
        rank_pos=1,
    )

    print("7. Compiling Kubeflow Pipeline YAML...")
    kfp_yaml = compile_kubeflow_pipeline(root / "kubeflow" / "spotify_prerank_pipeline.yaml")

    summary = {
        "model_fit": {"test_sub_percentage_mae": sub_pct_mae},
        "power_analysis": power_res,
        "hypothesis_test": hyp_res,
        "uplift_qini": {"qini_auc": qini_res["qini_auc"], "auuc": qini_res["auuc"], "n_holdout_obs": qini_res["n_holdout_obs"]},
        "robustness": {
            "api_outage_fallback": outage_res,
            "idfa_att_sensitivity": idfa_res,
            "template_cold_start": cold_tpl_res,
        },
        "double_ml": dml_res,
        "sample_counterfactual": cf_res,
        "sample_mindfuse_narrative": mindfuse_text,
        "kubeflow_pipeline_yaml": str(kfp_yaml),
    }
    (reports_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Executive Report
    cpr_pct = hyp_res["relative_cpr_change"] * 100
    ctr_pct = hyp_res["relative_ctr_lift"] * 100
    cpr_ci = [x * 100 for x in hyp_res["cpr_ci_95"]]
    report_md = f"""# Executive Report: Spotify-Style XGBoost Content Marketing Pre-Ranking

## 1. The Bottleneck
Combinatorial creative generation produces **{len(sample_slate)} variants per campaign** (across {len(templates_df)} templates: aspect ratios × themes × visual styles × animations × languages), while ad platforms optimize effectively for **4–8 creatives**.

## 2. Heuristic Baseline vs. ML Pre-Ranker
- **Heuristic Mean CPR**: \${hyp_res['heuristic_mean_cpr']:.2f} | **ML Mean CPR**: \${hyp_res['ml_mean_cpr']:.2f}
- **Relative CPR Change**: **{cpr_pct:.2f}%** (95% CI: [{cpr_ci[0]:.2f}%, {cpr_ci[1]:.2f}%])
- **Relative CTR Lift**: **+{ctr_pct:.2f}%** (Heuristic {hyp_res['heuristic_mean_ctr']*100:.2f}% → ML {hyp_res['ml_mean_ctr']*100:.2f}%)
- **Incremental Registrations Saved**: **+{hyp_res['incremental_registrations_saved']}** registrations at \${hyp_res['total_spend_usd']:,.2f} total spend.

## 3. Statistical Warrant & Causal Validation
- **Paired t-test p-value (CPR)**: `{hyp_res['cpr_paired_t_pval']:.3e}` | **Wilcoxon p-value**: `{hyp_res['cpr_wilcoxon_pval']:.3e}`
- **Pre-Registered MDE (-4.0%) Exceeded**: `{hyp_res['mde_exceeded']}`
- **Experimental Holdout Uplift**: Qini AUC = `{qini_res['qini_auc']:.4f}`, AUUC = `{qini_res['auuc']:.4f}`
- **Double ML Causal ATE (sub_percentage)**: `{dml_res['ate_sub_percentage']:+.4f}` (95% CI: [{dml_res['ate_ci_95'][0]:+.4f}, {dml_res['ate_ci_95'][1]:+.4f}])

## 4. Trust Layer & Stakeholder Narrative
- **MindFuse Sample**: {mindfuse_text}
- **Counterfactual (DiCE-style)**: {cf_res['counterfactual_text']}

## 5. Operational Resilience
- **API Outage Fallback**: Relative CPR degradation = `{outage_res['relative_cpr_degradation']*100:.2f}%` (Wilcoxon p = `{outage_res['wilcoxon_pval']:.4f}`, no significant degradation: `{outage_res['no_significant_degradation']}`)
- **IDFA/ATT Aggregated-Data Resilience**: `{idfa_res['relative_cpr_reduction_vs_heuristic']*100:.2f}%` CPR reduction vs. heuristic without user-level tracking.
- **Template Cold-Start Stress Test**: Unseen template mean CPR = `\${cold_tpl_res['unseen_template_mean_cpr']:.2f}` across {cold_tpl_res['n_held_out_templates']} held-out templates.
"""
    (reports_dir / "executive_report.md").write_text(report_md, encoding="utf-8")
    print("Done! All artifacts saved to reports/ and models/.")


if __name__ == "__main__":
    main()
