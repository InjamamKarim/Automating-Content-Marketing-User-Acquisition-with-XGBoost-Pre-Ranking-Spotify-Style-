# Automating Content Marketing User Acquisition with XGBoost Pre-Ranking (Spotify-Style)

A production-grade automated content marketing pre-ranking system that generates combinatorial creative ad variants at scale and uses a multi-window **XGBoost** regression ensemble (orchestrated via **Kubeflow Pipelines**) to select the top creatives per campaign—replacing fixed-weight heuristics with statistically validated, causally grounded, and explainable ranking.

---

## 1. Strategic Context & The Selection Bottleneck

Automated creative generation produces hundreds of variants per campaign (e.g., **240 variants** across **960 combinatorial templates**: aspect ratios × themes × visual styles × animations × languages). Ad platform auction algorithms (Facebook, Google UAC, TikTok) are designed to optimize across **4–8 creatives**, not hundreds.

This system implements a **pre-ranking layer** that narrows hundreds of candidates down to a diverse top-8 slate before ad platforms run their auctions:

| Stage | Approach | Key Characteristic |
| :--- | :--- | :--- |
| **Stage 1: Heuristic** | Fixed $\frac{1}{3}$ weights on popularity, historical share-of-registrations, and diversity | No learning; cannot condition on campaign/market/placement context |
| **Stage 2: ML Pre-Ranking** | XGBoost regression predicting continuous `sub_percentage` | Learns non-linear interactions across artist, campaign, and creative layers |
| **Stage 3: Daily Ensemble** | Rolling `[7d, 14d, 30d]` lookback ensemble + API outage fallback | Smooths platform non-stationarity, creative fatigue, and external outages |

---

## 2. System Architecture

### 4-Layer Feature Engineering & Cold-Start Handling
Implemented in [`src/spotify_prerank/features.py`](src/spotify_prerank/features.py):
- **Artist Metadata**: Popularity, genre, market presence, and cosine similarity to top-converting artists in the market (Artist Similarity Knowledge Graph).
- **Campaign Context**: Market, channel (`Facebook`, `Google_UAC`, `TikTok`), OS (`iOS`, `Android`), placement (`Feed`, `Stories`, `Reels`, `Search`), budget tier, and language localization match.
- **Creative Template**: Aspect ratio, theme, visual style, animation type, language, and cosine similarity to top-converting templates via 16-d CLIP-style embeddings ([`creative_generator.py`](src/spotify_prerank/creative_generator.py)).
- **Historical Performance**: Strictly lagged `7d`, `14d`, and `30d` rolling share-of-registrations, CTR, and relative CPS ratio, with similarity-weighted imputation for cold-start artists and unseen templates.

### Modeling, Diversity & Orchestration
- **XGBoost Pre-Ranker** ([`src/spotify_prerank/model.py`](src/spotify_prerank/model.py)): Tuned via **Optuna** (TPE sampler, 50 trials, shallow `max_depth` 4–6) and ensembled across 7-, 14-, and 30-day rolling lookback windows.
- **Post-Ranking Diversity Constraint** ([`src/spotify_prerank/heuristic.py`](src/spotify_prerank/heuristic.py)): Enforces a maximum of 2 creatives per genre in the top-8 slate *after* scoring rather than encoding diversity as a model feature.
- **Resilience Fallback**: Serves yesterday's cached rankings automatically if `api_available=False`.
- **Kubeflow Pipelines (KFP v2)** ([`src/spotify_prerank/pipeline.py`](src/spotify_prerank/pipeline.py)): Containerized DAG (`ingest_and_validate_op` → `train_ensemble_op` → `evaluate_gatekeep_op` → `batch_prerank_op`), compiled to [`kubeflow/spotify_prerank_pipeline.yaml`](kubeflow/spotify_prerank_pipeline.yaml).

---

## 3. Evaluation, Causal Validation & Explainable AI

- **Hypothesis Testing & Sequential Monitoring** ([`src/spotify_prerank/evaluation.py`](src/spotify_prerank/evaluation.py)):
  - Pre-registered power analysis, campaign-level paired $t$-test and Wilcoxon signed-rank test, 95% bootstrap CIs, Minimum Detectable Effect (MDE `-4.0%`) gatekeeping, and **O'Brien–Fleming** group sequential boundaries.
  - **Uplift Validation**: Qini AUC and AUUC (`scikit-uplift`) computed on the 20% randomized experimental holdout slice.
- **Robustness & Drift Monitoring** ([`src/spotify_prerank/robustness.py`](src/spotify_prerank/robustness.py)):
  - Platform API outage simulation, IDFA/ATT aggregated-data sensitivity check, 25% unseen-template cold-start stress test, and PSI / Kolmogorov–Smirnov drift monitoring on top SHAP features.
- **Explainable AI** ([`src/spotify_prerank/explainability.py`](src/spotify_prerank/explainability.py)):
  - **TreeSHAP** global summary and local waterfall explanations.
  - **DiCE-Style Counterfactuals** showing minimal changes needed to enter the top-8 slate.
  - **Double Machine Learning (DML)** cross-fitted Robinson CATE estimator separating predictive correlation (SHAP) from causal registration lift.
  - **MindFuse-Style Narratives** generating plain-language summaries for marketing stakeholders.

---

## 4. Observed Benchmark Results

From running `scripts/run_all.py` across 360 simulated campaigns (120 evaluation campaigns, 240 candidate variants/campaign):

| Metric | Result |
| :--- | :--- |
| **Relative CPR Change (ML vs. Heuristic)** | **-27.85%** (`$1.88` → `$1.36`, 95% CI `[-30.96%, -24.93%]`) |
| **Statistical Significance (CPR)** | Paired Wilcoxon $p = 6.80 \times 10^{-21}$ (pre-registered `-4.0%` MDE exceeded) |
| **Relative CTR Lift** | **+25.46%** (`5.00%` → `6.28%`, Wilcoxon $p = 1.56 \times 10^{-20}$) |
| **Incremental Registrations Saved** | **+44,021** registrations at `$216,218.12` total spend |
| **Experimental Holdout Uplift** | Qini AUC = `0.0408`, AUUC = `0.0620` |
| **Double ML Causal ATE (`sub_percentage`)** | `+0.0419` (95% CI `[+0.0295, +0.0543]`) |
| **API Outage Fallback** | `-1.26%` CPR difference (Wilcoxon $p = 0.0514$, no significant degradation) |
| **IDFA/ATT Aggregated-Data Resilience** | `27.60%` CPR reduction vs. heuristic without user-level data |

---

## 5. Repository Structure

```text
├── app/
│   └── streamlit_app.py              # Interactive Campaign Explorer & Executive Dashboard
├── configs/
│   └── config.yaml                   # Simulation, model, evaluation, and drift parameters
├── kubeflow/
│   ├── Dockerfile                    # Container image for KFP components
│   ├── compile_pipeline.py           # Compiles KFP v2 pipeline YAML
│   └── spotify_prerank_pipeline.yaml # Compiled Kubeflow DAG
├── reports/
│   ├── executive_report.md           # Auto-generated stakeholder narrative
│   ├── results_summary.json          # Full metrics, statistical tests, and robustness JSON
│   ├── drift_report.csv              # PSI & KS drift report
│   └── sequential_boundaries.csv     # O'Brien-Fleming interim boundaries
├── scripts/
│   └── run_all.py                    # End-to-end training, evaluation, XAI, and reporting
├── src/spotify_prerank/
│   ├── config.py
│   ├── creative_generator.py
│   ├── data_generator.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── features.py
│   ├── heuristic.py
│   ├── model.py
│   ├── pipeline.py
│   └── robustness.py
├── tests/                            # Pytest suite (8 tests covering all modules)
├── pyproject.toml
└── requirements.txt
```

---

## 6. Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
pytest -v
```

### 3. Run End-to-End Pipeline & Generate Executive Report
```bash
PYTHONPATH=src python scripts/run_all.py
```

### 4. Launch Interactive Streamlit Dashboard
```bash
PYTHONPATH=src streamlit run app/streamlit_app.py
```

### 5. Compile Kubeflow Pipeline YAML
```bash
PYTHONPATH=src python kubeflow/compile_pipeline.py
```
