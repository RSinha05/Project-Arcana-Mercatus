"""Tests for prince_engine.regime -- the Gaussian HMM regime detector."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

import numpy as np
import pytest

from prince_engine.regime import GaussianHMMRegimeDetector, RegimeState


def _three_regime_series(rng, trending_mean=0.025, separation_ok=True):
    trending = rng.normal(trending_mean, 0.006, 60)
    noise = rng.normal(0.0, 0.003, 60)
    sentiment = rng.normal(0.0, 0.045, 60)
    return np.concatenate([trending, noise, sentiment, trending, noise, sentiment])


def test_refuses_to_fit_on_too_few_observations():
    """A 3-state HMM on a handful of points produces a confident-looking but
    meaningless result -- the detector must refuse rather than return one."""
    det = GaussianHMMRegimeDetector()
    with pytest.raises(ValueError, match="too few"):
        det.fit(np.array([0.01, 0.02, -0.01, 0.0, 0.005]))


def test_does_not_collapse_all_states_to_the_same_mean():
    """Regression test for the exact failure mode this project's mean-seeding
    fix exists to prevent: an unseeded Gaussian HMM tends to collapse all
    component means together on noisy financial-style return data."""
    rng = np.random.default_rng(11)
    series = _three_regime_series(rng)
    det = GaussianHMMRegimeDetector()
    result = det.fit(series)
    # the 3 fitted means must be meaningfully spread out, not bunched together
    spread = result.means.max() - result.means.min()
    assert spread > 0.01


def test_cleanly_separates_well_separated_synthetic_regimes():
    rng = np.random.default_rng(7)
    series = _three_regime_series(rng, trending_mean=0.025)
    det = GaussianHMMRegimeDetector()
    result = det.fit(series)
    label_values = [s.value for s in result.state_labels]
    counts = {v: label_values.count(v) for v in set(label_values)}
    assert set(counts.keys()) == {"trending", "sentiment_extreme", "noise"}
    # each true regime block was 120 observations total -- expect a clean,
    # roughly even split, not one state swallowing the others
    assert all(c > 80 for c in counts.values())


def test_init_params_does_not_overwrite_seeded_covariances():
    """Regression test for a real bug found while building this: an earlier
    version passed init_params='cw', which told hmmlearn to auto-initialize
    covariances right back over the manually-seeded ones, silently undoing
    the anti-collapse fix's intent for the variance side."""
    rng = np.random.default_rng(7)
    series = _three_regime_series(rng)
    det = GaussianHMMRegimeDetector()
    result = det.fit(series)
    # variances must differ meaningfully across states for a 3-regime series
    # with genuinely different volatility per block -- if covars got
    # silently reset to one shared default, they'd all be near-identical
    assert result.variances.max() / result.variances.min() > 2.0


def test_predict_current_state_returns_a_valid_regime():
    rng = np.random.default_rng(7)
    series = _three_regime_series(rng)
    det = GaussianHMMRegimeDetector()
    det.fit(series)
    state = det.predict_current_state(series)
    assert isinstance(state, RegimeState)
