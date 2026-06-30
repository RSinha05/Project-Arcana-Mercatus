"""
virtu_equity.fx
================
Single source of truth for currency conversion used across loaders.

These are APPROXIMATE ANNUAL AVERAGE rates, included only so that
cross-market USD comparisons are directionally correct -- the INR
depreciated roughly 35% against the USD over FY2015-FY2025, so using one
static rate for the whole panel would distort every multi-year comparison
far more than a rough year-bucketed rate does.

Before any of this feeds a real capital-allocation decision, replace this
table with a verified daily/monthly series (RBI reference rate, or FRED's
DEXINUS) joined on the actual as_of_date rather than a fiscal-year bucket.
"""

from __future__ import annotations

# Indian fiscal year (ends March of the stated year) -> approx avg USD/INR
APPROX_USDINR_BY_FY: dict[int, float] = {
    2015: 61.1, 2016: 65.5, 2017: 67.1, 2018: 64.5, 2019: 69.9,
    2020: 70.9, 2021: 74.2, 2022: 74.5, 2023: 80.4, 2024: 82.8,
    2025: 84.5,
}


def inr_to_usd_rate(fiscal_year: int) -> float:
    """Returns the multiplier to convert INR -> USD for the given fiscal year
    (i.e. usd_amount = inr_amount * inr_to_usd_rate(fy)). Falls back to the
    nearest available year if the exact year isn't in the table, rather than
    raising -- a rough rate from the closest year is far better than a
    silent NaN propagating through every downstream USD column."""
    if fiscal_year in APPROX_USDINR_BY_FY:
        return 1.0 / APPROX_USDINR_BY_FY[fiscal_year]
    nearest = min(APPROX_USDINR_BY_FY, key=lambda y: abs(y - fiscal_year))
    return 1.0 / APPROX_USDINR_BY_FY[nearest]
