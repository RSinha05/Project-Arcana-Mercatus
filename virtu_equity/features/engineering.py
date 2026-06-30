"""
virtu_equity.features.engineering
====================================
Builds the feature matrix that fixes the two concrete flaws found in the
original spreadsheet models:

  1. NIFTY50_XGBoost_Model.xlsx leaked the target: its top features were
     market cap in OTHER years, which is mostly just "big companies stay
     big" rather than anything predictive. Every feature here is computed
     using ONLY fiscal years <= t when the row is "as of year t" -- there
     is no rolling/expanding window anywhere in this file that can see
     fiscal_year t+1 or later. `tests/test_no_leakage.py` checks this
     mechanically, not just by code review.

  2. NIFTY50_Regression_Model.xlsx pooled all 50 companies across all
     sectors into one cross-section and fit a single global regression --
     comparing a bank's ROE to an IT company's ROE on the same scale.
     Every feature that matters for ranking (valuation, profitability,
     leverage, growth) is converted to a z-score WITHIN (fiscal_year,
     unified_sector) before it reaches a model, so "cheap" and "high
     quality" mean cheap/high-quality RELATIVE TO SECTOR PEERS in the same
     period -- the standard convention in cross-sectional equity factor
     models, and the only way bank financials and IT financials belong in
     the same regression at all.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("virtu_equity.features")

TRAILING_WINDOW_YEARS = 3

# Raw column -> True if HIGHER raw value is "better" (profitability, growth),
# False if LOWER raw value is "better" (valuation multiples, leverage, vol).
# This sign convention is applied before z-scoring so every *_z feature in
# the final matrix points the same direction: higher z = more attractive.
_HIGHER_IS_BETTER = {
    "pe_ratio": False,
    "roe_pct": True,
    "roce_pct": True,
    "ebitda_margin_pct": True,
    "de_ratio": False,
    "ebitda_margin_vol_3y": False,
    "eps_growth_yoy": True,
    "revenue_growth_yoy": True,
    "roe_trend_3y": True,
}

FEATURE_COLUMNS = [f"{c}_z" for c in _HIGHER_IS_BETTER]


def add_trailing_and_growth_features(panel: pd.DataFrame, window: int = TRAILING_WINDOW_YEARS) -> pd.DataFrame:
    df = panel.sort_values(["entity_id", "fiscal_year"]).copy()
    g = df.groupby("entity_id", group_keys=False)

    # min_periods=2 by design: a "volatility" or "trend" computed from a
    # single observation is not a measurement, it's a divide-by-zero away
    # from looking like one. Rows without enough trailing history correctly
    # get NaN here rather than a fabricated value.
    df["ebitda_margin_vol_3y"] = g["ebitda_margin_pct"].apply(
        lambda s: s.rolling(window, min_periods=2).std()
    )
    df["roe_trend_3y"] = g["roe_pct"].apply(
        lambda s: s.rolling(window, min_periods=2).apply(_slope, raw=True)
    )
    df["eps_growth_yoy"] = g["eps_local"].apply(lambda s: s.pct_change())
    df["revenue_growth_yoy"] = g["revenue_usd_mm"].apply(lambda s: s.pct_change())
    df["de_ratio_change_yoy"] = g["de_ratio"].apply(lambda s: s.diff())
    return df


def _slope(y: np.ndarray) -> float:
    if np.isnan(y).sum() > 0 or len(y) < 2:
        return np.nan
    x = np.arange(len(y))
    return float(np.polyfit(x, y, 1)[0])


def add_cross_sectional_zscores(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    group_cols = ["fiscal_year", "unified_sector"]
    for raw_col, higher_is_better in _HIGHER_IS_BETTER.items():
        signed = df[raw_col] if higher_is_better else -df[raw_col]
        grp = signed.groupby([df[c] for c in group_cols])
        mean, std = grp.transform("mean"), grp.transform("std")
        z = (signed - mean) / std.replace(0, np.nan)
        df[f"{raw_col}_z"] = z
    return df


def add_forward_return_target(panel: pd.DataFrame, horizon_years: int = 1) -> pd.DataFrame:
    """forward_return_{h}y for the row at fiscal_year t = market cap return
    from t to t+h. Implemented as a forward shift WITHIN entity after
    sorting by year -- the only direction information is allowed to leak
    is backward (computing a feature from the past), never forward into a
    target without that being the explicit, intended label."""
    df = panel.sort_values(["entity_id", "fiscal_year"]).copy()
    g = df.groupby("entity_id", group_keys=False)
    future_mcap = g["market_cap_usd_mm"].shift(-horizon_years)
    df[f"forward_return_{horizon_years}y"] = future_mcap / df["market_cap_usd_mm"] - 1.0
    return df


def build_fundamentals_feature_panel(raw_panel: pd.DataFrame, horizon_years: int = 1) -> pd.DataFrame:
    df = add_trailing_and_growth_features(raw_panel)
    df = add_cross_sectional_zscores(df)
    df = add_forward_return_target(df, horizon_years=horizon_years)
    return df


def assemble_model_table(feature_panel: pd.DataFrame, horizon_years: int = 1) -> pd.DataFrame:
    """Drops rows that can't be used for training/eval and SAYS WHY, rather
    than silently dropping NaNs deep inside a model.fit() call."""
    target_col = f"forward_return_{horizon_years}y"
    required = FEATURE_COLUMNS + [target_col]
    n0 = len(feature_panel)
    out = feature_panel.dropna(subset=required).copy()
    logger.info(
        "assemble_model_table: kept %d/%d rows (dropped %d -- typically the "
        "first %d fiscal year(s) per entity lacking trailing history, and "
        "the final fiscal year per entity lacking a forward target)",
        len(out), n0, n0 - len(out), TRAILING_WINDOW_YEARS - 1,
    )
    return out


# ---------------------------------------------------------------------------
# Institutional positioning features
# ---------------------------------------------------------------------------

def compute_institutional_snapshot_features(positioning: pd.DataFrame) -> pd.DataFrame:
    """Per (entity_id, as_of_date): how many tracked holders own it, and how
    much aggregate value they hold. This is a LEVEL signal -- meaningful
    once enough funds are loaded that "held by many large funds" vs "held
    by none" is itself informative, even before any flow can be computed."""
    if positioning.empty:
        return positioning.assign(holder_count=[], total_holder_value_usd_mm=[])
    snap = (
        positioning.groupby(["entity_id", "as_of_date"])
        .agg(holder_count=("holder_id", "nunique"),
             total_holder_value_usd_mm=("market_value_usd_mm", "sum"))
        .reset_index()
    )
    return snap


def compute_institutional_flow(positioning: pd.DataFrame) -> pd.DataFrame:
    """Month-over-month change in a holder's position in an entity. Returns
    an EMPTY frame (not a frame full of NaNs, not a fabricated zero) when
    fewer than 2 distinct as_of_dates exist for a given holder+entity --
    flow is mathematically undefined from one snapshot, and a model
    silently fed NaN-as-zero here would learn "no recorded flow" as "no
    institution cares", which is a different and false claim."""
    if positioning.empty:
        return positioning.iloc[0:0]
    df = positioning.sort_values(["holder_id", "entity_id", "as_of_date"]).copy()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    g = df.groupby(["holder_id", "entity_id"])
    n_snapshots = g["as_of_date"].transform("nunique")
    eligible = df[n_snapshots >= 2].copy()
    if eligible.empty:
        logger.info(
            "compute_institutional_flow: 0 (holder, entity) pairs have >= 2 "
            "snapshot dates -- flow is undefined with only one fund-month "
            "loaded. Load a second month of the same scheme's disclosure to "
            "exercise this path."
        )
        return df.iloc[0:0]
    eligible["prior_value_usd_mm"] = eligible.groupby(["holder_id", "entity_id"])["market_value_usd_mm"].shift(1)
    eligible["flow_pct"] = eligible["market_value_usd_mm"] / eligible["prior_value_usd_mm"] - 1.0
    return eligible.dropna(subset=["flow_pct"])
