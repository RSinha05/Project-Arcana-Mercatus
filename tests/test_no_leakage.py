"""Mechanically verifies the no-lookahead claims made in features/engineering.py
and validation/walk_forward.py, instead of trusting the code comments."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

import numpy as np
import pandas as pd
import pytest

from virtu_equity.features.engineering import (
    add_forward_return_target,
    add_trailing_and_growth_features,
)
from virtu_equity.validation.walk_forward import (
    WalkForwardMode,
    assert_no_lookahead,
    generate_splits,
)


def _toy_panel():
    rows = []
    for entity in ["A", "B"]:
        for year in range(2015, 2021):
            rows.append({
                "entity_id": entity, "fiscal_year": year,
                "ebitda_margin_pct": 10 + year - 2015 + (5 if entity == "B" else 0),
                "roe_pct": 5 + 0.5 * (year - 2015),
                "eps_local": 1.0 * (1.1 ** (year - 2015)),
                "revenue_usd_mm": 100.0 * (1.05 ** (year - 2015)),
                "de_ratio": 1.0,
                "market_cap_usd_mm": 100.0 * (1.1 ** (year - 2015)),
            })
    return pd.DataFrame(rows)


def test_trailing_feature_at_year_t_unaffected_by_future_years():
    panel = _toy_panel()
    full = add_trailing_and_growth_features(panel)
    vol_at_2018_with_full_history = full[
        (full.entity_id == "A") & (full.fiscal_year == 2018)
    ]["ebitda_margin_vol_3y"].iloc[0]

    truncated = panel[panel["fiscal_year"] <= 2018]  # delete all "future" rows
    truncated_feat = add_trailing_and_growth_features(truncated)
    vol_at_2018_truncated = truncated_feat[
        (truncated_feat.entity_id == "A") & (truncated_feat.fiscal_year == 2018)
    ]["ebitda_margin_vol_3y"].iloc[0]

    # if the trailing window leaked future data, deleting future rows from
    # the input would change this value. it must not.
    assert np.isclose(vol_at_2018_with_full_history, vol_at_2018_truncated)


def test_forward_target_is_actually_forward():
    panel = _toy_panel()
    out = add_forward_return_target(panel, horizon_years=1)
    row_2015 = out[(out.entity_id == "A") & (out.fiscal_year == 2015)].iloc[0]
    mcap_2015 = panel[(panel.entity_id == "A") & (panel.fiscal_year == 2015)]["market_cap_usd_mm"].iloc[0]
    mcap_2016 = panel[(panel.entity_id == "A") & (panel.fiscal_year == 2016)]["market_cap_usd_mm"].iloc[0]
    assert np.isclose(row_2015["forward_return_1y"], mcap_2016 / mcap_2015 - 1.0)
    # the LAST fiscal year per entity has no future year to look at -> must be NaN, never 0 or fabricated
    row_2020 = out[(out.entity_id == "A") & (out.fiscal_year == 2020)].iloc[0]
    assert pd.isna(row_2020["forward_return_1y"])


def test_walk_forward_splits_never_train_on_test_year_or_later():
    panel = pd.DataFrame({"fiscal_year": list(range(2015, 2024)), "x": range(9)})
    for split in generate_splits(panel, mode=WalkForwardMode.ANCHORED, min_train_years=2):
        assert_no_lookahead(split)  # raises on violation
        assert max(split.train_years) < split.test_year


def test_rolling_mode_uses_only_the_trailing_window():
    panel = pd.DataFrame({"fiscal_year": list(range(2015, 2024)), "x": range(9)})
    splits = list(generate_splits(panel, mode=WalkForwardMode.ROLLING, rolling_window=3, min_train_years=2))
    for split in splits:
        assert len(split.train_years) <= 3
        assert all(split.test_year - 3 <= y < split.test_year for y in split.train_years)
