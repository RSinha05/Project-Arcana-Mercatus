"""Tests for the verified screener.in snapshot loader."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

import numpy as np

from virtu_equity.loaders.india_verified_snapshot import VerifiedScreenerSnapshotLoader
from virtu_equity.schema import FUNDAMENTALS_COLUMNS


def test_verified_panel_shape():
    panel = VerifiedScreenerSnapshotLoader().load_validated()
    assert list(panel.columns) == FUNDAMENTALS_COLUMNS
    assert panel["ticker"].nunique() == 6
    assert sorted(panel["fiscal_year"].unique()) == list(range(2015, 2025))


def test_bank_de_ratio_and_ebitda_margin_are_null_not_fabricated():
    """A bank's balance sheet doesn't have a conventional D/E or EBITDA
    margin -- the loader must leave these null rather than force a
    non-financial-company metric onto a financial institution."""
    panel = VerifiedScreenerSnapshotLoader().load_validated()
    sbin = panel[panel.ticker == "SBIN"]
    assert sbin["de_ratio"].isna().all()
    assert sbin["ebitda_margin_pct"].isna().all()


def test_non_bank_de_ratio_is_computed():
    panel = VerifiedScreenerSnapshotLoader().load_validated()
    ntpc = panel[panel.ticker == "NTPC"]
    assert ntpc["de_ratio"].notna().all()
    assert (ntpc["de_ratio"] > 0).all()


def test_source_confidence_higher_than_illustrative_dataset():
    from virtu_equity.loaders.india_fundamentals import SOURCE_CONFIDENCE_ILLUSTRATIVE
    panel = VerifiedScreenerSnapshotLoader().load_validated()
    assert panel["source_confidence"].iloc[0] > SOURCE_CONFIDENCE_ILLUSTRATIVE
