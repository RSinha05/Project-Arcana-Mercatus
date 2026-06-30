"""
virtu_equity.schema
====================
Unified, cross-market data contracts for the equity arm of Layer 1 (Virtu).

Every market-specific loader (India, US, Europe) must emit data conforming
to these schemas. This is what lets the feature engineering, modeling, and
validation code stay completely market-agnostic -- they never see a ticker
suffix, a currency, or a local sector taxonomy. All of that friction is
absorbed once, at the loader boundary.

Two tables:

1. FUNDAMENTALS PANEL  -- one row per (entity, fiscal_period)
2. POSITIONING PANEL   -- one row per (entity, as_of_date, holder)
   (institutional ownership snapshots: 13-F / AMFI monthly disclosure /
   UCITS-equivalent proxy, all coerced into the same shape)

Design choice: long/tidy panel format, not wide-by-year. The original
spreadsheet models (NIFTY50_Regression_Model.xlsx, NIFTY50_XGBoost_Model.xlsx)
were built on a WIDE, single-snapshot table (50 rows, one per company,
10 years of history flattened into columns). That shape is *why* both
models broke: it gives you 50 independent training examples no matter how
much history you stack into columns, and it forces the model to treat
"EPS in FY2015" and "EPS in FY2023" as two unrelated features instead of
the same feature at two points in time. A long panel turns 50 companies x
10 years into 500 (entity, time) observations, makes walk-forward
validation possible at all, and is the only shape that generalizes to
markets with different fiscal calendars (US Q-ends, Indian FY ends in
March, European mixed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Market(str, Enum):
    """IMPORTANT pandas gotcha, found while building the loaders: under
    pandas 3.0's newer 'str' backend dtype, vectorized equality against a
    str-mixin Enum member (e.g. `df["market"] == Market.US`) silently
    returns all-False -- even though scalar equality and isinstance both
    say they're equal. Always compare against `.value` (or load loaders
    that already store `.value`, as all loaders in this package do):
    `df["market"] == Market.US.value` or `df["market"] == "US"`. See
    tests/test_us_verified_snapshot.py::test_market_column_must_be_compared_via_value_not_enum_member
    for the pinned regression test."""
    INDIA = "IN"
    US = "US"
    EUROPE = "EU"


class UnifiedSector(str, Enum):
    """
    Coarse taxonomy every market-specific sector label gets mapped onto.
    Deliberately coarser than GICS (11 sectors) collapsed further, because
    NSE sector tags, AMFI industry tags, and GICS sub-industries do not
    have a clean 1:1 mapping at fine granularity. Cross-market comparisons
    (e.g. "is Indian IT cheaper than US Tech right now") only need to be
    honest at this resolution -- pretending otherwise just hides noise.
    """
    FINANCIALS = "Financials"            # banks, NBFC, insurance, fin. services
    TECHNOLOGY = "Technology"            # IT services, software, hardware
    ENERGY = "Energy"                    # oil & gas, consumable fuels
    INDUSTRIALS = "Industrials"          # infra, capital goods, aerospace/defense
    MATERIALS = "Materials"              # metals, mining, cement, chemicals
    CONSUMER_STAPLES = "Consumer Staples"
    CONSUMER_DISCRETIONARY = "Consumer Discretionary"  # auto, retail, jewellery
    HEALTHCARE = "Healthcare"            # pharma, hospitals
    UTILITIES = "Utilities"              # power generation/transmission
    TELECOM = "Telecom"
    CONGLOMERATE = "Conglomerate"        # genuinely diversified holdcos
    OTHER = "Other"


@dataclass(frozen=True)
class FundamentalsRow:
    """One (entity, fiscal_period) observation. Units are ALWAYS normalized
    to USD millions for cross-market comparability -- raw currency and the
    FX rate used are kept alongside so the conversion is auditable, never
    silently lossy."""

    entity_id: str                 # stable internal id, e.g. "IN:HDFCBANK"
    ticker: str                    # local exchange ticker, e.g. "HDFCBANK"
    company_name: str
    market: Market
    raw_sector: str                # sector label exactly as the source gave it
    unified_sector: UnifiedSector
    fiscal_year: int                # calendar year the fiscal period ENDS in
    fiscal_period_end: Optional[str] = None   # ISO date if known, else None

    market_cap_usd_mm: Optional[float] = None
    revenue_usd_mm: Optional[float] = None
    pat_usd_mm: Optional[float] = None         # profit after tax / net income
    ebitda_margin_pct: Optional[float] = None
    pe_ratio: Optional[float] = None
    roe_pct: Optional[float] = None
    roce_pct: Optional[float] = None
    de_ratio: Optional[float] = None           # debt / equity, x
    eps_local: Optional[float] = None          # EPS in LOCAL currency (per-share, FX-sensitive to normalize)

    raw_currency: str = "INR"
    fx_to_usd: Optional[float] = None          # rate applied to get *_usd_mm columns
    source: str = "unknown"
    source_confidence: float = 1.0             # 1.0 = verified filing, <1.0 = illustrative/estimated
    as_of_ingested: Optional[str] = None        # ISO timestamp of ingestion


@dataclass(frozen=True)
class PositioningRow:
    """One institutional holder's disclosed position in one entity, at one
    snapshot date. This is the long-format atom that 13-F filings, AMFI
    monthly portfolio disclosures, and (eventually) ETF holdings-as-proxy
    data all reduce to."""

    entity_id: str
    market: Market
    as_of_date: str                 # ISO date of the disclosure snapshot
    holder_id: str                  # fund/manager identifier
    holder_name: str
    holder_type: str                # "mutual_fund" | "13F_manager" | "etf_proxy" | ...
    shares_held: Optional[float] = None
    market_value_usd_mm: Optional[float] = None
    pct_of_holder_aum: Optional[float] = None   # this position's weight inside the HOLDER's portfolio
    source: str = "unknown"
    source_confidence: float = 1.0


FUNDAMENTALS_COLUMNS = list(FundamentalsRow.__dataclass_fields__.keys())
POSITIONING_COLUMNS = list(PositioningRow.__dataclass_fields__.keys())


# ---------------------------------------------------------------------------
# Sector taxonomy mapping -- raw label (as it appears in source data) -> UnifiedSector
# Extend this table every time a loader encounters an unmapped label; never
# guess silently inside a loader, because silent sector mis-mapping is the
# kind of bug that only shows up three months later as a weird cross-sector
# comparison.
# ---------------------------------------------------------------------------
INDIA_SECTOR_MAP: dict[str, UnifiedSector] = {
    "Banking": UnifiedSector.FINANCIALS,
    "NBFC": UnifiedSector.FINANCIALS,
    "Financial Services": UnifiedSector.FINANCIALS,
    "Insurance": UnifiedSector.FINANCIALS,
    "Finance": UnifiedSector.FINANCIALS,
    "IT Services": UnifiedSector.TECHNOLOGY,
    "Oil & Gas": UnifiedSector.ENERGY,
    "Oil": UnifiedSector.ENERGY,
    "Gas": UnifiedSector.ENERGY,
    "Petroleum Products": UnifiedSector.ENERGY,
    "Consumable Fuels": UnifiedSector.ENERGY,
    "Infrastructure": UnifiedSector.INDUSTRIALS,
    "Construction": UnifiedSector.INDUSTRIALS,
    "Aerospace & Defense": UnifiedSector.INDUSTRIALS,
    "Electrical Equipment": UnifiedSector.INDUSTRIALS,
    "Agricultural Commercial & Construction Vehicles": UnifiedSector.INDUSTRIALS,
    "Transport Services": UnifiedSector.INDUSTRIALS,
    "Steel": UnifiedSector.MATERIALS,
    "Metals": UnifiedSector.MATERIALS,
    "Mining": UnifiedSector.MATERIALS,
    "Minerals & Mining": UnifiedSector.MATERIALS,
    "Non - Ferrous Metals": UnifiedSector.MATERIALS,
    "Cement": UnifiedSector.MATERIALS,
    "Cement/Diversified": UnifiedSector.MATERIALS,
    "Paints": UnifiedSector.MATERIALS,
    "Fertilizers & Agrochemicals": UnifiedSector.MATERIALS,
    "FMCG": UnifiedSector.CONSUMER_STAPLES,
    "FMCG/Conglomerate": UnifiedSector.CONSUMER_STAPLES,
    "Automobile": UnifiedSector.CONSUMER_DISCRETIONARY,
    "Retail/Jewellery": UnifiedSector.CONSUMER_DISCRETIONARY,
    "Leisure Services": UnifiedSector.CONSUMER_DISCRETIONARY,
    "Pharma": UnifiedSector.HEALTHCARE,
    "Healthcare": UnifiedSector.HEALTHCARE,
    "Power": UnifiedSector.UTILITIES,
    "Telecom": UnifiedSector.TELECOM,
    "Conglomerate": UnifiedSector.CONGLOMERATE,
}

# US (GICS sector -> unified) and Europe (mirrors GICS, used by STOXX) share
# one map since both markets predominantly report GICS sectors.
GICS_SECTOR_MAP: dict[str, UnifiedSector] = {
    "Financials": UnifiedSector.FINANCIALS,
    "Information Technology": UnifiedSector.TECHNOLOGY,
    "Energy": UnifiedSector.ENERGY,
    "Industrials": UnifiedSector.INDUSTRIALS,
    "Materials": UnifiedSector.MATERIALS,
    "Consumer Staples": UnifiedSector.CONSUMER_STAPLES,
    "Consumer Discretionary": UnifiedSector.CONSUMER_DISCRETIONARY,
    "Health Care": UnifiedSector.HEALTHCARE,
    "Utilities": UnifiedSector.UTILITIES,
    "Communication Services": UnifiedSector.TELECOM,
    "Real Estate": UnifiedSector.OTHER,
}


def map_sector(raw_label: str, market: Market) -> UnifiedSector:
    table = INDIA_SECTOR_MAP if market == Market.INDIA else GICS_SECTOR_MAP
    if raw_label in table:
        return table[raw_label]
    # fall back to substring matching before giving up -- source labels are
    # not always exact ("Cement/Diversified" vs "Cement", "Oil" vs "Oil & Gas")
    for key, val in table.items():
        if key.lower() in raw_label.lower() or raw_label.lower() in key.lower():
            return val
    return UnifiedSector.OTHER
