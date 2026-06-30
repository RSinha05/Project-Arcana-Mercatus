"""Tests for validation metrics (known-answer cases) and the institutional
flow function's "insufficient data" behavior."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

import numpy as np
import pandas as pd

from virtu_equity.validation.metrics import information_coefficient, quintile_spread, summarize_ic_series
from virtu_equity.features.engineering import compute_institutional_flow


def test_ic_perfect_rank_correlation():
    score = pd.Series([1, 2, 3, 4, 5])
    ret = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05])
    assert np.isclose(information_coefficient(score, ret), 1.0)


def test_ic_perfect_inverse_correlation():
    score = pd.Series([1, 2, 3, 4, 5])
    ret = pd.Series([0.05, 0.04, 0.03, 0.02, 0.01])
    assert np.isclose(information_coefficient(score, ret), -1.0)


def test_ic_drops_nan_pairs_rather_than_zero_filling():
    score = pd.Series([1, 2, np.nan, 4, 5])
    ret = pd.Series([0.01, 0.02, 0.03, np.nan, 0.05])
    # only indices 0 and 4 are fully valid pairs -- too few for a stable
    # correlation, but the function must not silently treat the NaNs as 0
    score2 = pd.Series([1, 2, 3, 4, 5])
    ret2 = pd.Series([0.01, 0.02, 0.03, 0.04, np.nan])
    ic = information_coefficient(score2, ret2)
    assert np.isclose(ic, 1.0)  # remaining 4 pairs are still perfectly correlated


def test_summarize_ic_series_hit_rate_and_ir():
    ic_series = pd.Series([0.1, 0.05, -0.02, 0.08])
    summary = summarize_ic_series(ic_series)
    assert summary["n_periods"] == 4
    assert summary["hit_rate"] == 0.75
    assert np.isclose(summary["mean_ic"], ic_series.mean())


def test_institutional_flow_empty_with_single_snapshot():
    positioning = pd.DataFrame({
        "entity_id": ["IN:SBIN"], "holder_id": ["AMFI:FUND1"],
        "as_of_date": ["2025-01-31"], "market_value_usd_mm": [100.0],
    })
    flow = compute_institutional_flow(positioning)
    assert flow.empty  # mathematically undefined with one snapshot -- must not fabricate a number


def test_institutional_flow_computes_with_two_snapshots():
    positioning = pd.DataFrame({
        "entity_id": ["IN:SBIN", "IN:SBIN"], "holder_id": ["AMFI:FUND1", "AMFI:FUND1"],
        "as_of_date": ["2025-01-31", "2025-02-28"], "market_value_usd_mm": [100.0, 110.0],
    })
    flow = compute_institutional_flow(positioning)
    assert len(flow) == 1
    assert np.isclose(flow["flow_pct"].iloc[0], 0.10)
