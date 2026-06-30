"""
virtu_equity.loaders.us_edgar
================================
UPDATE: the claim this module originally made -- "this sandbox cannot
reach SEC EDGAR" -- is WRONG, and was disproven in-session. SEC EDGAR's
public XBRL API requires no API key, and unlike Alpha Vantage/Finnhub, it
is reachable through the same search-then-web_fetch path that worked for
screener.in. Proven working in this session, live:
  - GET https://www.sec.gov/files/company_tickers.json (bulk ticker->CIK
    map, ~1000+ companies) -- fetched successfully, full response.
  - GET https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json
    (Apple, every XBRL concept ever filed) -- fetched successfully.

What this means: `edgartools` itself still can't run from the BASH sandbox
(its HTTP calls originate inside the bash container, which is network-
restricted to package registries only). But Claude's `web_fetch` tool is a
separate execution path, unrestricted by that allow-list, and CAN reach
data.sec.gov directly -- the same way india_verified_snapshot.py reads
data fetched from screener.in via web_fetch rather than via bash.

WHAT WASN'T COMPLETED THIS SESSION, HONESTLY: the full companyfacts
response for one company is large enough that a single fetch truncated
before reaching the concepts actually needed (Revenues, NetIncomeLoss,
EarningsPerShareDiluted, StockholdersEquity, Liabilities are alphabetically
later than where the truncation hit). The fix is straightforward and
already validated as a *pattern* -- use the narrower companyconcept
endpoint, one metric at a time:
  GET https://data.sec.gov/api/xbrl/companyconcept/CIK{padded}/us-gaap/{concept}.json
This returns one concept's full time series, a much smaller payload. Each
URL needs to be surfaced via web_search first (the same exact-URL
permission rule documented in india_verified_snapshot.py applies), then
fetched. This was not done for enough concepts/tickers to populate a
cache file in this session -- doing so for real US coverage is the
concrete next step, following the exact india_verified_snapshot.py
pattern: search -> fetch -> cache as JSON -> loader reads the cache.

No numbers below are fabricated from training-data recall to fill that
gap -- that would defeat the entire point of a "verified" loader. The
class below remains the edgartools-based reference implementation for
local execution (still useful: it handles 13-F and Form 4 in one call,
which the JSON API path would require assembling by hand), kept as
documentation of the intended end-state architecture, not as a claim that
this sandbox can't get real EDGAR data by other means -- it can, and that
path should be built out next as `india_verified_snapshot.py` was.
"""

from __future__ import annotations

import logging

import pandas as pd

from virtu_equity.loaders.base import FundamentalsLoader, PositioningLoader
from virtu_equity.schema import Market, map_sector

logger = logging.getLogger("virtu_equity.loaders.us_edgar")


class NetworkUnavailableError(ConnectionError):
    pass


def _require_network(domain_hint: str) -> None:
    raise NetworkUnavailableError(
        f"This class ({domain_hint}) assumes edgartools making HTTP calls "
        f"from inside the bash sandbox, which IS network-restricted. That "
        f"specific path is genuinely blocked. It is NOT the only path to "
        f"real EDGAR data, though -- see the module docstring: web_fetch "
        f"(search the exact URL first, then fetch it) reached data.sec.gov "
        f"successfully in this session, unauthenticated. Build a "
        f"SecEdgarVerifiedSnapshotLoader following the india_verified_"
        f"snapshot.py pattern instead of routing around this error here."
    )


class SecEdgarFundamentalsLoader(FundamentalsLoader):
    market_name = "US (SEC EDGAR via edgartools)"

    def __init__(self, tickers: list[str], identity_email: str, fiscal_years: tuple[int, int] = (2015, 2024)):
        """`identity_email` is mandatory and goes straight into edgartools'
        set_identity() call -- SEC EDGAR's fair-access policy requires a real
        contact string on every request, not a generic header."""
        self.tickers = tickers
        self.identity_email = identity_email
        self.fiscal_years = fiscal_years

    def load(self) -> pd.DataFrame:
        try:
            import edgartools  # noqa: F401  -- imported here, not at module scope, so this file
            # still imports cleanly (and is testable) even where edgartools isn't installed/network-reachable.
        except ImportError:
            _require_network("pypi.org to install edgartools, then api.sec.gov / www.sec.gov to query it")

        _require_network("api.sec.gov / www.sec.gov")

        # --- Reference implementation, runs once network access exists ---
        # from edgartools import Company, set_identity
        # set_identity(self.identity_email)
        # records = []
        # for ticker in self.tickers:
        #     company = Company(ticker)
        #     facts = company.get_facts()
        #     for fy in range(self.fiscal_years[0], self.fiscal_years[1] + 1):
        #         period_facts = facts.for_fiscal_year(fy)  # exact API surface depends on edgartools version --
        #         # verify against the installed version's docs before relying on this call shape.
        #         records.append({
        #             "entity_id": f"US:{ticker}",
        #             "ticker": ticker,
        #             "company_name": company.name,
        #             "market": Market.US,
        #             "raw_sector": company.sic_description,
        #             "unified_sector": map_sector(company.sic_description, Market.US),
        #             "fiscal_year": fy,
        #             "revenue_usd_mm": period_facts.get("Revenues") / 1e6 if period_facts.get("Revenues") else None,
        #             "pat_usd_mm": period_facts.get("NetIncomeLoss") / 1e6 if period_facts.get("NetIncomeLoss") else None,
        #             "de_ratio": _safe_div(period_facts.get("Liabilities"), period_facts.get("StockholdersEquity")),
        #             "raw_currency": "USD", "fx_to_usd": 1.0,
        #             "source": "SEC EDGAR XBRL via edgartools", "source_confidence": 0.97,
        #         })
        # return pd.DataFrame(records)
        raise NotImplementedError  # unreachable: _require_network already raised


class ThirteenFPositioningLoader(PositioningLoader):
    market_name = "US (13-F via edgartools)"

    def __init__(self, cik_list: list[str], identity_email: str):
        self.cik_list = cik_list
        self.identity_email = identity_email

    def load(self) -> pd.DataFrame:
        _require_network("api.sec.gov / www.sec.gov")
        # --- Reference implementation ---
        # from edgartools import set_identity, get_filings
        # set_identity(self.identity_email)
        # records = []
        # for cik in self.cik_list:
        #     for filing in get_filings(cik=cik, form="13F-HR"):
        #         holdings = filing.holdings()  # exact accessor depends on edgartools version
        #         for row in holdings.itertuples():
        #             records.append({
        #                 "entity_id": f"US:{row.cusip_or_ticker}",  # CUSIP -> ticker reconciliation needed,
        #                 # same pattern as entity_mapping.py for India's ISIN -> ticker
        #                 "market": Market.US,
        #                 "as_of_date": filing.period_of_report,
        #                 "holder_id": f"13F:{cik}",
        #                 "holder_name": filing.filer_name,
        #                 "holder_type": "13F_manager",
        #                 "shares_held": row.shares,
        #                 "market_value_usd_mm": row.value_usd / 1e6,
        #                 "source": "SEC EDGAR 13F-HR via edgartools", "source_confidence": 0.97,
        #             })
        # return pd.DataFrame(records)
        raise NotImplementedError
