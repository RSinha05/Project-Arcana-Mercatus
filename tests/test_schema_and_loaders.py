"""Sanity tests for the unified schema and the India loaders, run against the
real uploaded files. These are integration tests by design -- the point is
to catch exactly the kind of bug (column-collision, date mis-parse) that
unit tests against synthetic fixtures would never surface."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

import pandas as pd
import pytest

from virtu_equity.entity_mapping import isin_entity_to_ticker_entity
from virtu_equity.loaders.india_fundamentals import IndiaNifty50FundamentalsLoader
from virtu_equity.loaders.india_institutional import AmfiMonthlyDisclosureLoader
from virtu_equity.schema import FUNDAMENTALS_COLUMNS, POSITIONING_COLUMNS, Market, map_sector

FUNDAMENTALS_PATH = "/mnt/user-data/uploads/NIFTY50_10Year_Dataset.xlsx"
AMFI_PATH = "/mnt/user-data/uploads/ADITYA_BIRLA_SUN_LIFE_PSU_EQUITY_FUND.xlsx"


def test_fundamentals_panel_shape_and_keys():
    panel = IndiaNifty50FundamentalsLoader(FUNDAMENTALS_PATH).load_validated()
    assert list(panel.columns) == FUNDAMENTALS_COLUMNS
    assert panel["entity_id"].nunique() == 50
    assert sorted(panel["fiscal_year"].unique()) == list(range(2015, 2025))
    assert not panel.duplicated(subset=["entity_id", "fiscal_year"]).any()
    assert panel.isna().sum().sum() == 0  # this specific source has full coverage; a real feed might not


def test_nifty_average_row_excluded():
    panel = IndiaNifty50FundamentalsLoader(FUNDAMENTALS_PATH).load()
    assert "NIFTY 50 Average" not in panel["company_name"].values


def test_positioning_loader_date_parsed_correctly():
    """Regression test for the real bug caught while building this: pandas'
    to_datetime silently parses 'January 31,2025' (no space after the
    comma) as year 0001 instead of raising. If this ever regresses, every
    downstream FX lookup and flow calculation silently breaks."""
    pos = AmfiMonthlyDisclosureLoader(AMFI_PATH).load_validated()
    dates = pd.to_datetime(pos["as_of_date"])
    assert (dates.dt.year == 2025).all()
    assert (dates.dt.month == 1).all()


def test_positioning_panel_matches_filed_subtotal():
    """The fund's own filed 'Sub Total' for listed equity was 0.97217678 of
    net assets -- if our parsed % column doesn't reproduce that, the ISIN
    filter or the header offset is wrong."""
    pos = AmfiMonthlyDisclosureLoader(AMFI_PATH).load_validated()
    assert abs(pos["pct_of_holder_aum"].sum() - 0.97217678) < 1e-4


def test_entity_reconciliation_covers_known_overlap():
    pos = AmfiMonthlyDisclosureLoader(AMFI_PATH).load_validated()
    mapped = pos["entity_id"].apply(isin_entity_to_ticker_entity)
    assert mapped.notna().sum() == 6  # SBIN, NTPC, POWERGRID, ONGC, COALINDIA, BPCL
    assert set(mapped.dropna()) == {"IN:SBIN", "IN:NTPC", "IN:POWERGRID", "IN:ONGC", "IN:COALINDIA", "IN:BPCL"}


def test_sector_mapping_has_no_silent_fallback_for_known_labels():
    from virtu_equity.schema import UnifiedSector
    assert map_sector("Banking", Market.INDIA) == UnifiedSector.FINANCIALS
    assert map_sector("IT Services", Market.INDIA) == UnifiedSector.TECHNOLOGY
    assert map_sector("Health Care", Market.US) == UnifiedSector.HEALTHCARE
