"""
virtu_equity.entity_mapping
=============================
AMFI disclosures key holdings by ISIN. The NIFTY50 fundamentals workbook
keys companies by NSE ticker (it has no ISIN column at all). Nothing
upstream can be joined across the two data families without resolving
this, so it has to be solved once, explicitly, here -- not patched with a
fuzzy name-match inside the feature engineering code, which is exactly the
kind of implicit join logic that silently breaks the next time someone
renames "Bharti Airtel Ltd." to "Bharti Airtel Limited" in a new file.

This table is MANUALLY CURATED and covers only the entities that overlap
between the one fund file currently loaded and the NIFTY50 universe. NSE
publishes an authoritative ISIN <-> symbol master (the "Securities
available for trading" file); before reconciling more than a handful of
names, pull that master list instead of extending this dict by hand --
manual curation does not scale and is exactly the kind of thing that
produces a silent, hard-to-notice mis-join three months from now.
"""

from __future__ import annotations

# ISIN -> NSE ticker, for entities verified present in both
# ADITYA_BIRLA_SUN_LIFE_PSU_EQUITY_FUND.xlsx and NIFTY50_10Year_Dataset.xlsx
ISIN_TO_NSE_TICKER: dict[str, str] = {
    "INE062A01020": "SBIN",        # State Bank of India
    "INE733E01010": "NTPC",        # NTPC Limited
    "INE752E01010": "POWERGRID",   # Power Grid Corporation of India
    "INE213A01029": "ONGC",        # Oil & Natural Gas Corporation
    "INE522F01014": "COALINDIA",   # Coal India Limited
    "INE029A01011": "BPCL",        # Bharat Petroleum Corporation Limited
}


def isin_entity_to_ticker_entity(isin_entity_id: str) -> str | None:
    """'IN:INE062A01020' -> 'IN:SBIN'. Returns None if unmapped (most AMFI
    holdings won't be, until the universe of fundamentals data is expanded
    beyond NIFTY50 or the ISIN master list is wired in)."""
    if not isin_entity_id.startswith("IN:"):
        return None
    isin = isin_entity_id[3:]
    ticker = ISIN_TO_NSE_TICKER.get(isin)
    return f"IN:{ticker}" if ticker else None
