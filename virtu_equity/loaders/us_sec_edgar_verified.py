"""
virtu_equity.loaders.us_sec_edgar_verified
==============================================
Reads verified_snapshots/sec_edgar_cache.json -- real data fetched from
data.sec.gov via the web_fetch tool in conversation (see that file's
_meta block and the us_edgar.py module docstring for how). This is the US
equivalent of india_verified_snapshot.py: a thin, 100%-real proof of
concept rather than a populated dataset. Currently one company (AAPL),
one concept (Revenues), three fiscal years -- intentionally not padded
out with anything not actually fetched and checked.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from virtu_equity.loaders.base import FundamentalsLoader
from virtu_equity.schema import Market, map_sector

logger = logging.getLogger("virtu_equity.loaders.us_verified")

CACHE_PATH = Path(__file__).parent / "verified_snapshots" / "sec_edgar_cache.json"


class VerifiedSecEdgarSnapshotLoader(FundamentalsLoader):
    market_name = "US (verified, SEC EDGAR cached snapshot)"

    def __init__(self, cache_path: Path = CACHE_PATH):
        self.cache_path = cache_path

    def load(self) -> pd.DataFrame:
        with open(self.cache_path) as f:
            cache = json.load(f)
        meta = cache.pop("_meta", {})
        logger.info(
            "Loading verified US snapshot -- entities: %s, concepts: %s. "
            "This is a proof-of-concept slice, not populated coverage.",
            meta.get("entities_covered"), meta.get("concepts_covered"),
        )

        rows = []
        for ticker, payload in cache.items():
            for year_str, metrics in payload["by_year"].items():
                fy = int(year_str)
                rows.append({
                    "entity_id": f"US:{ticker}",
                    "ticker": ticker,
                    "company_name": payload["company_name"],
                    "market": Market.US.value,
                    "raw_sector": payload["sector"],
                    "unified_sector": map_sector(payload["sector"], Market.US),
                    "fiscal_year": fy,
                    "fiscal_period_end": metrics["fy_end"],
                    "market_cap_usd_mm": None,   # not fetched this session -- same honest gap as India's market cap
                    "revenue_usd_mm": metrics["revenue_usd"] / 1e6,
                    "pat_usd_mm": None,           # NetIncomeLoss not fetched this session (see cache _meta)
                    "ebitda_margin_pct": None,
                    "pe_ratio": None,
                    "roe_pct": None,
                    "roce_pct": None,
                    "de_ratio": None,
                    "eps_local": None,
                    "raw_currency": "USD",
                    "fx_to_usd": 1.0,
                    "source": f"SEC EDGAR XBRL companyconcept API (verified, accn {metrics['accn']})",
                    "source_confidence": 0.97,    # regulator-filed XBRL data, directly from the primary source
                    "as_of_ingested": pd.Timestamp.now(tz="UTC").isoformat(),
                })
        return pd.DataFrame(rows)
