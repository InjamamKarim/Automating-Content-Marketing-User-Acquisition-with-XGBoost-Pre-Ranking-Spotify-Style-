"""Tests for statistical hypothesis testing, sequential boundaries, Qini, and drift monitoring."""

import numpy as np
import pandas as pd

from spotify_prerank.evaluation import (
    compute_power_analysis,
    obrien_fleming_sequential_check,
    paired_campaign_hypothesis_test,
)
from spotify_prerank.robustness import compute_drift_report


def test_power_analysis_and_paired_test():
    pwr = compute_power_analysis(baseline_cpr_mean=10.0, baseline_cpr_std=2.5, target_rel_reduction=0.10)
    assert pwr["required_campaigns_per_variant"] > 0

    rng = np.random.default_rng(7)
    n = 40
    h_cpr = rng.normal(10.0, 1.0, size=n)
    m_cpr = h_cpr * 0.88 + rng.normal(0.0, 0.2, size=n)
    h_df = pd.DataFrame(
        {
            "campaign_id": [f"C{i}" for i in range(n)],
            "day": np.arange(n),
            "cpr": h_cpr,
            "ctr": rng.uniform(0.02, 0.04, size=n),
            "spend_usd": np.full(n, 1000.0),
            "registrations": (1000.0 / h_cpr).astype(int),
        }
    )
    m_df = pd.DataFrame(
        {
            "campaign_id": [f"C{i}" for i in range(n)],
            "day": np.arange(n),
            "cpr": m_cpr,
            "ctr": h_df["ctr"] * 1.12,
            "spend_usd": np.full(n, 1000.0),
            "registrations": (1000.0 / m_cpr).astype(int),
        }
    )
    res = paired_campaign_hypothesis_test(h_df, m_df, mde_rel_reduction=0.04, n_bootstrap=200)
    assert res["cpr_wilcoxon_pval"] < 0.05
    assert res["mde_exceeded"] is True

    seq = obrien_fleming_sequential_check(h_df, m_df, n_looks=4)
    assert len(seq) == 4
    assert seq["obf_z_boundary"].iloc[0] > seq["obf_z_boundary"].iloc[-1]


def test_drift_report():
    rng = np.random.default_rng(1)
    tr = pd.DataFrame({"f1": rng.normal(0, 1, 500), "f2": rng.normal(0, 1, 500)})
    sv = pd.DataFrame({"f1": rng.normal(0, 1, 500), "f2": rng.normal(2.5, 1, 500)})
    rep = compute_drift_report(tr, sv, ["f1", "f2"])
    assert rep.loc[rep["feature"] == "f1", "status"].iloc[0] == "OK"
    assert rep.loc[rep["feature"] == "f2", "status"].iloc[0] == "ALERT"
