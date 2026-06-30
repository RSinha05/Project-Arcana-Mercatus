"""
virtu_equity.loaders.india_fundamentals
=========================================
Parses NIFTY50_10Year_Dataset.xlsx into the unified FundamentalsRow panel.

IMPORTANT -- read before trusting any number that comes out of this loader:
the source workbook's own "Disclaimer" sheet states the figures are
"APPROXIMATE / ILLUSTRATIVE ... calibrated to broadly reflect historical
magnitudes but involve rounding, sector averaging, and stochastic
smoothing" and explicitly says not to use it for investment decisions
without independent verification. This loader is therefore a SCHEMA AND
METHODOLOGY harness, not a source of truth. It is built so that swapping
in real data (Screener.in exports, NSE/BSE filings, or a paid feed) later
requires changing only `VERIFIED_SOURCE = False` and the read path below
-- none of the parsing/melting/validation logic should need to change.

Two known data-quality artifacts in the source file are surfaced as
warnings rather than silently fixed (silently "fixing" source data is how
you end up with a model nobody can audit):
  1. "TCS" / "Tata Consultancy" and "Wipro" / "Wipro2" appear to be the
     same real-world company entered twice under different tickers
     (TCS2, WIPRO2) with different illustrative figures.
  2. A "NIFTY 50 Average" aggregate row appears in several sheets and must
     be excluded from entity-level data.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from virtu_equity.fx import inr_to_usd_rate
from virtu_equity.loaders.base import FundamentalsLoader
from virtu_equity.schema import Market, map_sector

logger = logging.getLogger("virtu_equity.loaders.india")

VERIFIED_SOURCE = False  # flip to True once this reads a verified feed, not the illustrative workbook
SOURCE_CONFIDENCE_ILLUSTRATIVE = 0.35  # deliberately low; this is not audited data

FISCAL_YEARS = list(range(2015, 2025))

_NON_ENTITY_NAMES = {"nifty 50 average", "nan"}


def _clean_companies(df: pd.DataFrame, name_col: str = "Company") -> pd.DataFrame:
    df = df.copy()
    df = df[~df[name_col].isna()]
    df = df[~df[name_col].astype(str).str.strip().str.lower().isin(_NON_ENTITY_NAMES)]
    return df


def _melt_simple_sheet(xls: pd.ExcelFile, sheet: str, value_name: str) -> pd.DataFrame:
    """For sheets shaped: Company | Sector | FY2015 ... FY2024 (one value/year)."""
    df = pd.read_excel(xls, sheet_name=sheet, header=1)
    df = _clean_companies(df)
    year_cols = [c for c in df.columns if re.match(r"^FY20\d\d$", str(c))]
    long = df.melt(
        id_vars=["Company", "Sector"], value_vars=year_cols,
        var_name="fiscal_year", value_name=value_name,
    )
    long["fiscal_year"] = long["fiscal_year"].str.replace("FY", "", regex=False).astype(int)
    return long


def _melt_dual_header_sheet(
    xls: pd.ExcelFile, sheet: str, value_names: tuple[str, str]
) -> pd.DataFrame:
    """For sheets shaped: Company | Sector | FY2015{sub1,sub2} | FY2016{sub1,sub2} ...
    i.e. ROE ROCE and Revenue PAT, where row 0 has the FY merged-header and
    row 1 has the two sub-metric names, data starts row 2 (0-indexed)."""
    raw = pd.read_excel(xls, sheet_name=sheet, header=None)
    fy_header_row, sub_header_row = raw.iloc[1], raw.iloc[2]
    data = raw.iloc[3:].reset_index(drop=True)
    data = data.rename(columns={0: "_blank", 1: "Company", 2: "Sector"})
    data = _clean_companies(data, name_col="Company")

    records = []
    col = 3
    while col < raw.shape[1]:
        fy_label = fy_header_row[col]
        if pd.isna(fy_label):
            col += 1
            continue
        year = int(re.sub(r"\D", "", str(fy_label)))
        sub1_col, sub2_col = col, col + 1
        chunk = data[["Company", "Sector", sub1_col, sub2_col]].copy()
        chunk.columns = ["Company", "Sector", value_names[0], value_names[1]]
        chunk["fiscal_year"] = year
        records.append(chunk)
        col += 2
    return pd.concat(records, ignore_index=True)


class IndiaNifty50FundamentalsLoader(FundamentalsLoader):
    market_name = "India (NIFTY 50)"

    def __init__(self, path: str):
        self.path = path

    def load(self) -> pd.DataFrame:
        xls = pd.ExcelFile(self.path)

        company_info = pd.read_excel(xls, sheet_name="Company Info", header=1)
        company_info = company_info.rename(columns={"Company Name": "Company", "NSE Ticker": "ticker"})
        company_info = company_info[["Company", "ticker"]]  # Sector comes from the metric sheets themselves

        market_cap = _melt_simple_sheet(xls, "Market Cap", "market_cap_inr_cr")
        pe = _melt_simple_sheet(xls, "PE Ratio", "pe_ratio")
        ebitda = _melt_simple_sheet(xls, "EBITDA Margin", "ebitda_margin_pct")
        de = _melt_simple_sheet(xls, "DE Ratio", "de_ratio")
        eps = _melt_simple_sheet(xls, "EPS", "eps_local")
        roe_roce = _melt_dual_header_sheet(xls, "ROE ROCE", ("roe_pct", "roce_pct"))
        rev_pat = _melt_dual_header_sheet(xls, "Revenue PAT", ("revenue_inr_cr", "pat_inr_cr"))

        panel = market_cap
        for other in [pe, ebitda, de, eps, roe_roce, rev_pat]:
            panel = panel.merge(other, on=["Company", "Sector", "fiscal_year"], how="outer")

        panel = panel.merge(company_info, on="Company", how="left")
        missing_ticker = panel[panel["ticker"].isna()]["Company"].unique()
        if len(missing_ticker):
            logger.warning("No ticker found in Company Info for: %s", list(missing_ticker))
            panel = panel.dropna(subset=["ticker"])

        panel["entity_id"] = "IN:" + panel["ticker"].astype(str)
        panel["market"] = Market.INDIA.value
        panel["unified_sector"] = panel["Sector"].apply(lambda s: map_sector(s, Market.INDIA))
        panel["fx_to_usd"] = panel["fiscal_year"].apply(inr_to_usd_rate)

        panel["market_cap_usd_mm"] = panel["market_cap_inr_cr"] * 10.0 * panel["fx_to_usd"]  # 1 Cr = 10 mm INR
        panel["revenue_usd_mm"] = panel["revenue_inr_cr"] * 10.0 * panel["fx_to_usd"]
        panel["pat_usd_mm"] = panel["pat_inr_cr"] * 10.0 * panel["fx_to_usd"]

        panel = panel.rename(columns={
            "Company": "company_name", "Sector": "raw_sector",
        })
        panel["raw_currency"] = "INR"
        panel["source"] = "NIFTY50_10Year_Dataset.xlsx (illustrative)" if not VERIFIED_SOURCE else "verified"
        panel["source_confidence"] = SOURCE_CONFIDENCE_ILLUSTRATIVE
        panel["as_of_ingested"] = pd.Timestamp.now(tz="UTC").isoformat()
        panel["fiscal_period_end"] = panel["fiscal_year"].apply(lambda y: f"{y}-03-31")

        self._warn_on_probable_duplicate_entities(panel)

        keep = [
            "entity_id", "ticker", "company_name", "market", "raw_sector", "unified_sector",
            "fiscal_year", "fiscal_period_end", "market_cap_usd_mm", "revenue_usd_mm", "pat_usd_mm",
            "ebitda_margin_pct", "pe_ratio", "roe_pct", "roce_pct", "de_ratio", "eps_local",
            "raw_currency", "fx_to_usd", "source", "source_confidence", "as_of_ingested",
        ]
        return panel[keep]

    # Pairs identified by direct inspection of this specific workbook that the
    # generic substring check below can't catch (neither string contains the
    # other), but which are almost certainly the same real-world company.
    _KNOWN_ALIAS_PAIRS = [("TCS", "Tata Consultancy")]

    @classmethod
    def _warn_on_probable_duplicate_entities(cls, panel: pd.DataFrame) -> None:
        names = panel["company_name"].dropna().unique()
        name_set = set(names)
        flagged = set()
        for a in names:
            for b in names:
                if a >= b:
                    continue
                a_norm, b_norm = a.lower().replace(" ", ""), b.lower().replace(" ", "")
                if a_norm in b_norm or b_norm in a_norm:
                    flagged.add((a, b))
        for a, b in cls._KNOWN_ALIAS_PAIRS:
            if a in name_set and b in name_set:
                flagged.add((a, b))
        if flagged:
            logger.warning(
                "Probable duplicate real-world entities detected under different "
                "tickers (likely a source-data generation artifact, not two "
                "distinct companies): %s. They are kept as separate entity_ids "
                "for fidelity to source, but should be reconciled once verified "
                "data replaces the illustrative workbook.",
                sorted(flagged),
            )
