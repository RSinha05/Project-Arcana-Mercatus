"""
virtu_equity.models.scoring
==============================
Two things live here:

1. `run_walk_forward_evaluation` -- fits a model fresh on every walk-
   forward split (never reuses a model trained with future data) and
   scores it with IC / quintile spread per held-out fiscal year. This is
   the actual replacement for the original models' single LOO-CV number.

2. `to_percentile_score` -- converts a raw model prediction into a 0-100
   score WITHIN its own fiscal-year cross-section, the same convention
   used elsewhere in this project for PAS (Prince Advantage Score). A raw
   regression prediction is in "forward return" units and not meaningful
   on its own; a percentile rank against same-period peers is.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from virtu_equity.validation.metrics import information_coefficient, quintile_spread, summarize_ic_series
from virtu_equity.validation.walk_forward import WalkForwardMode, assert_no_lookahead, generate_splits


def run_walk_forward_evaluation(
    model_table: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    model_factory: Callable[[], object],
    mode: WalkForwardMode = WalkForwardMode.ANCHORED,
    min_train_years: int = 2,
) -> tuple[pd.DataFrame, pd.Series]:
    """Returns (per_test_year_metrics, oos_predictions). oos_predictions is
    indexed identically to model_table and holds NaN for any row that was
    never in a test fold (e.g. the first min_train_years of history)."""
    per_year_rows = []
    oos_predictions = pd.Series(np.nan, index=model_table.index, dtype=float)

    for split in generate_splits(model_table, mode=mode, min_train_years=min_train_years):
        assert_no_lookahead(split)
        train = model_table.loc[split.train_index]
        test = model_table.loc[split.test_index]

        model = model_factory()
        model.fit(train[feature_columns], train[target_column])
        preds = model.predict(test[feature_columns])
        oos_predictions.loc[test.index] = preds

        ic = information_coefficient(pd.Series(preds, index=test.index), test[target_column])
        qspread = quintile_spread(pd.Series(preds, index=test.index), test[target_column])
        per_year_rows.append({
            "test_year": split.test_year,
            "n_train": len(train),
            "n_test": len(test),
            "ic": ic,
            "quintile_spread": qspread["spread"],
            "top_q_mean_return": qspread["top_q_mean"],
            "bottom_q_mean_return": qspread["bottom_q_mean"],
        })

    per_year = pd.DataFrame(per_year_rows)
    return per_year, oos_predictions


def to_percentile_score(predictions: pd.Series, fiscal_year: pd.Series) -> pd.Series:
    df = pd.DataFrame({"pred": predictions, "fy": fiscal_year})
    pct = df.groupby("fy")["pred"].rank(pct=True) * 100.0
    return pct


def evaluate_against_naive_baseline(
    model_table: pd.DataFrame, target_column: str, naive_feature: str = "pe_ratio_z"
) -> dict:
    """Context check: does the model beat just ranking on a single simple
    factor (trailing relative valuation)? If a multi-feature model can't
    out-IC the single cheapest available factor, the extra complexity
    isn't paying for itself on this data."""
    ic_per_year = (
        model_table.groupby("fiscal_year")
        .apply(lambda d: information_coefficient(d[naive_feature], d[target_column]), include_groups=False)
    )
    return {"naive_feature": naive_feature, **summarize_ic_series(ic_per_year)}
