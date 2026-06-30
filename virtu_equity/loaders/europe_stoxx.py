"""
virtu_equity.loaders.europe_stoxx
====================================
Same interface, same network-gating story as us_edgar.py -- this also
cannot run in this sandbox (needs an ETF sponsor's site and a fundamentals
vendor, neither on the allow-list). The bigger issue for Europe isn't
execution, it's that the DATA ITSELF is structurally thinner than India
or the US, and that's true regardless of where this code runs:

  - UNIVERSE: no single regulator publishes a clean constituent list the
    way SEC/NSE effectively do. The workaround used here is to read a
    large UCITS ETF's daily holdings file (e.g. iShares STOXX Europe 600
    UCITS ETF) as a free proxy for constituents + weights, since those are
    published voluntarily and are far more current than relying on STOXX's
    own periodic factsheet PDF.
  - FUNDAMENTALS: several vendors (Finnhub, EODHD, Alpha Vantage all offer
    free tiers) but free-tier fundamentals coverage outside the US is
    inconsistent vendor to vendor -- expect to need a paid tier or to
    accept partial coverage for the full STOXX 600.
  - INSTITUTIONAL POSITIONING: this is the real gap, not a free-tier
    inconvenience. UCITS funds report granular positions to ESMA/national
    regulators under AIFMD/SFTR, but that data is NOT public. There is no
    European AMFI or 13-F equivalent at the position level. Realistic
    options, none of them as good as the India/US data: (a) infer crowding
    from aggregate ETF fund-flow data (public, but only fund-level not
    stock-level), (b) use options/derivatives positioning as a proxy,
    (c) accept that the European equity score is valuation/quality-only
    with no institutional-flow term. This loader currently implements
    none of the three -- `EuropeInstitutionalProxyLoader.load()` returns
    an empty, correctly-shaped frame rather than fabricating a signal,
    until one of those approaches is actually built and decided on.
"""

from __future__ import annotations

import pandas as pd

from virtu_equity.loaders.base import FundamentalsLoader, PositioningLoader
from virtu_equity.schema import POSITIONING_COLUMNS, Market


class NetworkUnavailableError(ConnectionError):
    pass


def _require_network(domain_hint: str) -> None:
    raise NetworkUnavailableError(
        f"europe_stoxx loader needs to reach {domain_hint}, not on this "
        f"sandbox's network allow-list. Run locally."
    )


class StoxxEtfProxyFundamentalsLoader(FundamentalsLoader):
    market_name = "Europe (STOXX 600, ETF-holdings-as-proxy universe)"

    def __init__(self, etf_holdings_url: str, fundamentals_api_key: str):
        self.etf_holdings_url = etf_holdings_url
        self.fundamentals_api_key = fundamentals_api_key

    def load(self) -> pd.DataFrame:
        _require_network("the ETF sponsor's holdings-file URL and a fundamentals vendor API")
        # --- Reference implementation sketch ---
        # 1. download the ETF sponsor's published daily holdings CSV/XLSX
        #    (constituent name, ISIN/SEDOL, weight, sector, country)
        # 2. for each constituent, call a fundamentals vendor (Finnhub /
        #    EODHD / Alpha Vantage) keyed by ISIN or the vendor's own symbol
        #    mapping -- this reconciliation step is the European analogue
        #    of entity_mapping.py and will need its own curated/derived map
        # 3. shape into FundamentalsRow exactly as india_fundamentals.py does,
        #    with raw_currency set per-constituent (STOXX 600 spans EUR, GBP,
        #    CHF, SEK, etc. -- do not assume EUR for the whole index)
        raise NotImplementedError


class EuropeInstitutionalProxyLoader(PositioningLoader):
    market_name = "Europe (no direct positioning data source -- placeholder)"

    def load(self) -> pd.DataFrame:
        # Deliberately returns an empty, correctly-shaped frame instead of
        # raising or fabricating rows: there is currently no implemented
        # data source for this, and that's a true statement about the data
        # landscape, not a bug to silently work around.
        return pd.DataFrame(columns=POSITIONING_COLUMNS)
