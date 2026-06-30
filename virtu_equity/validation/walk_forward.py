"""
virtu_equity.validation.walk_forward
=======================================
Same discipline as the project's existing backtesting/walk_forward.py:
ANCHORED (expanding window) and ROLLING (fixed trailing window) modes,
split by fiscal year instead of by date, since this panel is annual.

Why this matters here specifically: the original NIFTY50_Regression_Model
and NIFTY50_XGBoost_Model both validated with Leave-One-Out cross-
validation over the 50 COMPANIES, which shuffles companies in and out of
the training set but never tests on a time period the model didn't
already see in some other company's row. That's a defensible CV scheme
for a one-shot cross-sectional fit, but it cannot tell you whether the
model would have worked if you'd actually had to commit to it before a
fiscal year started. Walk-forward by year is the only scheme that asks
that question.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator

import pandas as pd


class WalkForwardMode(str, Enum):
    ANCHORED = "anchored"   # train on ALL years strictly before the test year
    ROLLING = "rolling"     # train on a fixed-size trailing window of years


@dataclass(frozen=True)
class WalkForwardSplit:
    test_year: int
    train_years: tuple[int, ...]
    train_index: pd.Index
    test_index: pd.Index


def generate_splits(
    model_table: pd.DataFrame,
    mode: WalkForwardMode = WalkForwardMode.ANCHORED,
    min_train_years: int = 2,
    rolling_window: int = 3,
    year_col: str = "fiscal_year",
) -> Iterator[WalkForwardSplit]:
    years = sorted(model_table[year_col].unique())
    for i, test_year in enumerate(years):
        if mode == WalkForwardMode.ANCHORED:
            train_years = tuple(y for y in years if y < test_year)
        else:
            train_years = tuple(y for y in years if test_year - rolling_window <= y < test_year)
        if len(train_years) < min_train_years:
            continue  # not enough history yet -- skip rather than train on a near-empty set
        train_mask = model_table[year_col].isin(train_years)
        test_mask = model_table[year_col] == test_year
        if test_mask.sum() == 0:
            continue
        yield WalkForwardSplit(
            test_year=test_year,
            train_years=train_years,
            train_index=model_table.index[train_mask],
            test_index=model_table.index[test_mask],
        )


def assert_no_lookahead(split: WalkForwardSplit) -> None:
    """A train year >= the test year anywhere is a contract violation, full
    stop -- this is intentionally an assertion (loud failure), not a log
    warning, because a quiet leak here invalidates every downstream metric."""
    assert all(y < split.test_year for y in split.train_years), (
        f"Lookahead violation: test_year={split.test_year} but train_years "
        f"includes a year >= test_year: {split.train_years}"
    )
