"""Tests for the (intentionally thin) verified US SEC EDGAR snapshot loader."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

from virtu_equity.loaders.us_sec_edgar_verified import VerifiedSecEdgarSnapshotLoader
from virtu_equity.schema import FUNDAMENTALS_COLUMNS, Market


def test_us_verified_panel_shape():
    panel = VerifiedSecEdgarSnapshotLoader().load_validated()
    assert list(panel.columns) == FUNDAMENTALS_COLUMNS
    assert (panel["market"] == Market.US.value).all()
    assert sorted(panel["fiscal_year"].unique()) == [2016, 2017, 2018]


def test_apple_revenue_matches_verified_sec_filing():
    """Pinned to the actual fetched SEC EDGAR value, not a recalled estimate."""
    panel = VerifiedSecEdgarSnapshotLoader().load_validated()
    fy2018 = panel[(panel.ticker == "AAPL") & (panel.fiscal_year == 2018)].iloc[0]
    assert fy2018["revenue_usd_mm"] == 265595.0


def test_market_column_must_be_compared_via_value_not_enum_member():
    """Documents a real pandas 3.0 gotcha found while building this: under
    pandas's newer 'str' backend dtype, vectorized equality against a
    str-mixin Enum member silently returns all-False, even though that
    same enum member passes scalar equality (x == Market.US) and
    isinstance(Market.US, str) is True. Comparing against Market.US.value
    (or any plain string) works correctly. Convention going forward:
    NEVER compare a market/sector column against an enum member directly
    in vectorized pandas code -- always use .value."""
    panel = VerifiedSecEdgarSnapshotLoader().load_validated()
    assert (panel["market"] == Market.US.value).all()
    assert (panel["market"] == "US").all()
    assert panel["market"].iloc[0] == Market.US          # scalar comparison DOES work
    assert not (panel["market"] == Market.US).all()      # vectorized comparison to the enum member does NOT


def test_unfetched_fields_are_null_not_fabricated():
    """Net income, EPS, market cap, etc. were not fetched this session --
    must be null, not filled from training-data recall."""
    panel = VerifiedSecEdgarSnapshotLoader().load_validated()
    assert panel["pat_usd_mm"].isna().all()
    assert panel["market_cap_usd_mm"].isna().all()
    assert panel["eps_local"].isna().all()
