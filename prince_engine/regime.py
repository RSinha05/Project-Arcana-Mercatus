"""
prince_engine.regime
=======================
Layer 2 (Fortuna): 3-state Gaussian HMM regime detection over a return
series -- trending, sentiment_extreme, noise.

HONEST DATA CAVEAT, stated once here rather than buried: a 3-state HMM
needs a reasonably long, reasonably high-frequency return series (daily
or monthly, dozens to hundreds of observations) to fit something
meaningful. virtu_equity currently only has ANNUAL fundamentals (10
observations per entity) -- nowhere near enough for genuine regime
detection, and real NIFTY/index price history wasn't fetchable this
session (NSE/investing.com/Yahoo's history pages are all behind
JS-rendered download buttons or login walls, unlike screener.in's static
pages or SEC EDGAR's public JSON API). This module is therefore built
and tested against a clearly-labeled SYNTHETIC return series with
engineered regime structure -- it proves the HMM logic is correct, it
does NOT claim to have detected real market regimes. Swapping in a real
daily/monthly return series (once one is sourced) requires no code
changes here, only a different input array.

Known fix (carried over from this project's prior build): a Gaussian HMM
fit without explicit mean initialization tends to collapse all states to
similar means on noisy, low-signal financial return data. This module
always seeds GaussianHMM.means_ from sorted return quantiles before
fitting, which is what prevents that collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from hmmlearn.hmm import GaussianHMM


class RegimeState(str, Enum):
    """CAUTION, found while testing this module: np.array([RegimeState.X, ...])
    silently coerces each member via str(), which for a plain Enum returns
    'RegimeState.MEMBER_NAME' (not the .value), AND numpy picks a fixed
    unicode width that can truncate longer names outright (observed:
    'RegimeState.SENTIMENT_EXTREME' truncated to 'RegimeState.SENTI').
    Vectorized equality against the array is then silently wrong on top of
    that. Never wrap a list of these in np.array() directly -- extract
    .value first, or keep them in a plain Python list/use pandas with
    .value as documented in virtu_equity/schema.py for the same family of
    bug with Market."""
    TRENDING = "trending"
    SENTIMENT_EXTREME = "sentiment_extreme"
    NOISE = "noise"


@dataclass(frozen=True)
class RegimeFitResult:
    states: np.ndarray            # int array, one state index per observation
    state_labels: list[RegimeState]   # the RegimeState each fitted state index maps to
    means: np.ndarray
    variances: np.ndarray
    transition_matrix: np.ndarray
    log_likelihood: float


class GaussianHMMRegimeDetector:
    """3-state Gaussian HMM over a 1-D return series."""

    N_STATES = 3

    def __init__(self, random_state: int = 42, n_iter: int = 200):
        self.random_state = random_state
        self.n_iter = n_iter
        self._model: GaussianHMM | None = None
        self._state_label_map: dict[int, RegimeState] | None = None

    def fit(self, returns: np.ndarray) -> RegimeFitResult:
        returns = np.asarray(returns, dtype=float).reshape(-1, 1)
        if len(returns) < self.N_STATES * 5:
            raise ValueError(
                f"{len(returns)} observations is too few to fit a {self.N_STATES}-state "
                f"HMM meaningfully (rule of thumb: >= {self.N_STATES * 5}, and that's still "
                f"thin -- prefer >= 100 for anything production-grade). Refusing to fit "
                f"and silently return a result that looks confident but isn't."
            )

        model = GaussianHMM(
            n_components=self.N_STATES, covariance_type="diag",
            n_iter=self.n_iter, random_state=self.random_state,
            # init_params lists the params hmmlearn is ALLOWED to auto-initialize.
            # 's'=startprob, 't'=transmat are fine to auto-init. 'm' and 'c' are
            # deliberately excluded so our manually-seeded means_/covars_ below
            # survive as the EM algorithm's starting point, which is the entire
            # point of seeding them -- including 'c' here (an earlier version of
            # this code had "cw", which let hmmlearn silently overwrite the
            # manually-set covariances right back to its own default).
            init_params="st",
        )

        # The fix: seed means from sorted quantiles of the data (low/mid/high
        # return regimes) instead of letting hmmlearn's default k-means-ish
        # init pick something that can collapse on noisy financial returns.
        sorted_returns = np.sort(returns.flatten())
        n = len(sorted_returns)
        model.means_ = np.array([
            [sorted_returns[int(n * 0.15)]],   # low-return / drawdown-leaning seed
            [sorted_returns[int(n * 0.50)]],   # median seed
            [sorted_returns[int(n * 0.85)]],   # high-return seed
        ])
        model.covars_ = np.array([[np.var(returns)]] * self.N_STATES)

        model.fit(returns)
        states = model.predict(returns)
        log_likelihood = model.score(returns)

        means = model.means_.flatten()
        variances = model.covars_.flatten()
        label_map = self._assign_labels(means, variances)

        self._model = model
        self._state_label_map = label_map

        return RegimeFitResult(
            states=states,
            state_labels=[label_map[s] for s in states],
            means=means,
            variances=variances,
            transition_matrix=model.transmat_,
            log_likelihood=log_likelihood,
        )

    @staticmethod
    def _assign_labels(means: np.ndarray, variances: np.ndarray) -> dict[int, RegimeState]:
        """Highest |mean| relative to its own variance -> trending (a
        persistent directional move beats its own noise). Highest variance,
        not already claimed -> sentiment_extreme (volatile swings). The
        remaining state -> noise. This is a deliberately simple, auditable
        rule -- not a black box -- consistent with how a quant would want
        to sanity-check which fitted state means what before trusting it."""
        n = len(means)
        directional_strength = np.abs(means) / np.sqrt(variances + 1e-12)
        order_by_directional = np.argsort(-directional_strength)
        trending_state = int(order_by_directional[0])

        remaining = [s for s in range(n) if s != trending_state]
        sentiment_state = max(remaining, key=lambda s: variances[s])
        noise_states = [s for s in remaining if s != sentiment_state]

        label_map = {trending_state: RegimeState.TRENDING, sentiment_state: RegimeState.SENTIMENT_EXTREME}
        for s in noise_states:
            label_map[s] = RegimeState.NOISE
        return label_map

    def predict_current_state(self, returns: np.ndarray) -> RegimeState:
        if self._model is None or self._state_label_map is None:
            raise RuntimeError("Call .fit() before .predict_current_state()")
        returns = np.asarray(returns, dtype=float).reshape(-1, 1)
        states = self._model.predict(returns)
        return self._state_label_map[int(states[-1])]
