"""
virtu_equity.loaders.india_verified_snapshot
================================================
Reads the cached, REAL data in verified_snapshots/screener_in_cache.json --
fetched from screener.in's public consolidated-financials pages via the
web_fetch tool in conversation, not via this sandbox's bash network (which
can't reach screener.in; see README.md) -- into the same FundamentalsRow
schema the illustrative loader produces.

Only 3 of the 50 NIFTY50 tickers are covered (SBIN, NTPC, POWERGRID),
deliberately: this proves the verified-data path end to end (including a
real methodological wrinkle -- EBITDA margin and D/E aren't meaningful for
a bank's balance sheet and are correctly left null for SBIN, not forced),
rather than committing to scrape, parse, and sanity-check all 50 names'
worth of sector-specific reporting quirks inside this conversation. The
loader interface and the parsing logic do not change to scale this up --
only the cache file needs more entries, gathered the same way (or, for a
real production run, via an actual scraper hitting these same public
pages with rate limiting and a contact-identifying user agent).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from virtu_equity.fx import inr_to_usd_rate
from virtu_equity.loaders.base import FundamentalsLoader
from virtu_equity.schema import Market, map_sector

logger = logging.getLogger("virtu_equity.loaders.india_verified")

CACHE_PATH = Path(__file__).parent / "verified_snapshots" / "screener_in_cache.json"


class VerifiedScreenerSnapshotLoader(FundamentalsLoader):
    market_name = "India (verified, screener.in cached snapshot)"

    def __init__(self, cache_path: Path = CACHE_PATH):
        self.cache_path = cache_path

    def load(self) -> pd.DataFrame:
        with open(self.cache_path) as f:
            cache = json.load(f)
        meta = cache.pop("_meta", {})
        logger.info("Loading verified snapshot covering tickers: %s (NOT covered yet: %s)",
                    meta.get("tickers_covered"), meta.get("tickers_not_yet_covered"))

        rows = []
        for ticker, payload in cache.items():
            for year_str, metrics in payload["by_year"].items():
                fy = int(year_str)
                fx = inr_to_usd_rate(fy)
                de_ratio = None
                if {"borrowings_cr", "equity_cr", "reserves_cr"} <= metrics.keys():
                    equity_base = metrics["equity_cr"] + metrics["reserves_cr"]
                    de_ratio = metrics["borrowings_cr"] / equity_base if equity_base else None
                rows.append({
                    "entity_id": f"IN:{ticker}",
                    "ticker": ticker,
                    "company_name": payload["company_name"],
                    "market": Market.INDIA.value,
                    "raw_sector": payload["sector"],
                    "unified_sector": map_sector(payload["sector"], Market.INDIA),
                    "fiscal_year": fy,
                    "fiscal_period_end": f"{fy}-03-31",
                    "market_cap_usd_mm": None,  # not pulled in this pass -- see cache file _meta caveats
                    "revenue_usd_mm": metrics["revenue_cr"] * 10.0 * fx,
                    "pat_usd_mm": metrics["pat_cr"] * 10.0 * fx,
                    "ebitda_margin_pct": metrics.get("ebitda_margin_pct"),  # null for SBIN -- not meaningful for a bank
                    "pe_ratio": None,  # needs the market cap series this pass didn't pull
                    "roe_pct": metrics.get("roe_pct"),
                    "roce_pct": metrics.get("roce_pct"),
                    "de_ratio": de_ratio,  # null for SBIN -- not meaningful for a bank's capital structure
                    "eps_local": metrics.get("eps"),
                    "raw_currency": "INR",
                    "fx_to_usd": fx,
                    "source": "screener.in (verified, fetched in-conversation, cached)",
                    "source_confidence": 0.90,
                    "as_of_ingested": pd.Timestamp.now(tz="UTC").isoformat(),
                })
        return pd.DataFrame(rows)
