"""
virtu_equity.validation.metrics
==================================
The original models reported R^2 (in-sample 0.44, LOO-CV -0.19 for the
regression; LOO-CV 0.92 for the XGBoost model, achieved mostly by reading
off lagged market cap). None of those numbers answer the question that
actually matters for a ranking/scoring system: if you sorted companies by
this score, would the top of the list actually outperform the bottom
going forward?

That question is what Information Coefficient (the Spearman rank
correlation between predicted score and realized forward return) and
quintile spread are built to answer, and they're the standard evaluation
metrics for cross-sectional equity factor models for exactly that reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def information_coefficient(predicted_score: pd.Series, forward_return: pd.Series) -> float:
    """Spearman rank correlation. NaN-safe: pairs with a NaN in either
    series are dropped (not zero-filled) before correlating."""
    df = pd.DataFrame({"score": predicted_score, "ret": forward_return}).dropna()
    if len(df) < 3:
        return np.nan
    ic, _ = spearmanr(df["score"], df["ret"])
    return float(ic)


def quintile_spread(predicted_score: pd.Series, forward_return: pd.Series, n_quantiles: int = 5) -> dict:
    """Average forward return of the top quintile (by predicted score) minus
    the bottom quintile, within this one cross-section. This is the metric
    that translates most directly into 'would a long-top/short-bottom
    portfolio built on this score have made money in this period'."""
    df = pd.DataFrame({"score": predicted_score, "ret": forward_return}).dropna()
    if len(df) < n_quantiles * 2:
        return {"top_q_mean": np.nan, "bottom_q_mean": np.nan, "spread": np.nan, "n": len(df)}
    df["q"] = pd.qcut(df["score"], n_quantiles, labels=False, duplicates="drop")
    top_q, bottom_q = df["q"].max(), df["q"].min()
    top_mean = df.loc[df["q"] == top_q, "ret"].mean()
    bottom_mean = df.loc[df["q"] == bottom_q, "ret"].mean()
    return {"top_q_mean": top_mean, "bottom_q_mean": bottom_mean, "spread": top_mean - bottom_mean, "n": len(df)}


def summarize_ic_series(ic_by_period: pd.Series) -> dict:
    """The standard factor-research summary of a time series of per-period
    ICs: mean, the 'information ratio' (mean/std -- how reliable the signal
    is across periods, not just how strong it is in one), and hit rate."""
    s = ic_by_period.dropna()
    if s.empty:
        return {"mean_ic": np.nan, "ic_information_ratio": np.nan, "hit_rate": np.nan, "n_periods": 0}
    mean_ic = s.mean()
    ir = mean_ic / s.std(ddof=1) if s.std(ddof=1) and len(s) > 1 else np.nan
    hit_rate = (s > 0).mean()
    return {"mean_ic": float(mean_ic), "ic_information_ratio": float(ir),
            "hit_rate": float(hit_rate), "n_periods": int(len(s))}
