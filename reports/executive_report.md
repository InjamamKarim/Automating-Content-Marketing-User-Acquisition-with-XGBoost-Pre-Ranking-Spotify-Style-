# Executive Report: Spotify-Style XGBoost Content Marketing Pre-Ranking

## 1. The Bottleneck
Combinatorial creative generation produces **240 variants per campaign** (across 960 templates: aspect ratios × themes × visual styles × animations × languages), while ad platforms optimize effectively for **4–8 creatives**.

## 2. Heuristic Baseline vs. ML Pre-Ranker
- **Heuristic Mean CPR**: \$1.88 | **ML Mean CPR**: \$1.36
- **Relative CPR Change**: **-27.85%** (95% CI: [-30.96%, -24.93%])
- **Relative CTR Lift**: **+25.46%** (Heuristic 5.00% → ML 6.28%)
- **Incremental Registrations Saved**: **+44021** registrations at \$216,218.12 total spend.

## 3. Statistical Warrant & Causal Validation
- **Paired t-test p-value (CPR)**: `3.443e-23` | **Wilcoxon p-value**: `6.800e-21`
- **Pre-Registered MDE (-4.0%) Exceeded**: `True`
- **Experimental Holdout Uplift**: Qini AUC = `0.0408`, AUUC = `0.0620`
- **Double ML Causal ATE (sub_percentage)**: `+0.0419` (95% CI: [+0.0295, +0.0543])

## 4. Trust Layer & Stakeholder Narrative
- **MindFuse Sample**: **Artist_022_K-Pop** (K-Pop, 1:1 Kinetic Text, lang=ja) ranked **#1** for **JP / TikTok (Feed)** with a predicted share-of-registrations of **0.375**. Key drivers: hist sub pct 14d (boosted by +0.077); is localized language (boosted by +0.069); artist sim to top converters (boosted by +0.019).
- **Counterfactual (DiCE-style)**: Currently #120 (score=0.1213 vs cutoff=0.2578). Switching to 9:16 Motion Cover changes predicted score to 0.1167.

## 5. Operational Resilience
- **API Outage Fallback**: Relative CPR degradation = `-1.26%` (Wilcoxon p = `0.0514`, no significant degradation: `True`)
- **IDFA/ATT Aggregated-Data Resilience**: `27.60%` CPR reduction vs. heuristic without user-level tracking.
- **Template Cold-Start Stress Test**: Unseen template mean CPR = `\$1.65` across 240 held-out templates.
