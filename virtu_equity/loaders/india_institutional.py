"""
virtu_equity.loaders.india_institutional
==========================================
Parses AMFI-mandated "Monthly Portfolio Statement" disclosures (the format
every Indian mutual fund scheme publishes every month) into the unified
PositioningRow panel.

This is India's structural equivalent of a US 13-F: a regulator-mandated,
periodic, public disclosure of exactly what an institutional manager
holds. Unlike a 13-F (quarterly, 45-day filing lag, $100mm+ AUM threshold
only), AMFI disclosures are MONTHLY and cover essentially every scheme
regardless of size -- which means the eventual aggregate signal (sum
flows across the ~40 AMCs that run equity schemes) should be both fresher
and broader-coverage than the US institutional-flow analogue once enough
fund-months are loaded. Right now this loader has exactly one fund, one
month (ADITYA_BIRLA_SUN_LIFE_PSU_EQUITY_FUND.xlsx, Jan 2025) -- enough to
prove the parser is correct, nowhere near enough to compute a real flow
signal. Flow requires >= 2 consecutive months for the SAME fund; that
comparison is implemented in features/engineering.py and will simply
produce nothing until more fund-month files are supplied.

A valid Indian ISIN is the filter that separates real equity holdings from
the section headers, subtotal rows, and cash/TREPS lines that AMFI's
template mixes into the same column -- those rows have no ISIN at all.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from virtu_equity.fx import inr_to_usd_rate
from virtu_equity.loaders.base import PositioningLoader
from virtu_equity.schema import Market

logger = logging.getLogger("virtu_equity.loaders.india_institutional")

ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def _fiscal_year_of(date: pd.Timestamp) -> int:
    """Indian fiscal year ends March 31; FY label = the calendar year it ends in."""
    return date.year if date.month <= 3 else date.year + 1


class AmfiMonthlyDisclosureLoader(PositioningLoader):
    """One instance per (fund, month) workbook. In production this would be
    pointed at AMFI's bulk disclosure portal and looped across every scheme
    and month; that crawl needs network access this sandbox doesn't have
    (see README), so today it's parameterized by a local file path."""

    market_name = "India (AMFI monthly disclosure)"

    def __init__(self, path: str, holder_name: str | None = None):
        self.path = path
        self._holder_name_override = holder_name

    def load(self) -> pd.DataFrame:
        xls = pd.ExcelFile(self.path)
        sheet = xls.sheet_names[0]
        raw = pd.read_excel(xls, sheet_name=sheet, header=None)

        holder_name = self._holder_name_override or str(raw.iloc[0, 1]).strip()
        as_of_text = str(raw.iloc[2, 1])
        as_of_match = re.search(r"as on\s+([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", as_of_text)
        if not as_of_match:
            raise ValueError(f"Could not parse the 'Monthly Portfolio Statement as on ...' "
                              f"date out of: {as_of_text!r}")
        month_name, day, year = as_of_match.groups()
        # NOTE: pd.to_datetime("January 31,2025") (no space after the comma --
        # exactly how AMFI templates often render it) silently parses to year
        # 0001 instead of raising. Building the string with an explicit space
        # avoids relying on that parser's free-form leniency at all.
        as_of_date = pd.to_datetime(f"{month_name} {day}, {year}")

        header_row_idx = 3
        data = raw.iloc[header_row_idx + 1:].copy()
        data.columns = ["_blank", "instrument_name", "isin", "industry",
                         "quantity", "market_value_lacs", "pct_net_assets",
                         "yield_", "yield_to_call"][: data.shape[1]]

        data = data[data["isin"].astype(str).str.match(ISIN_PATTERN, na=False)]
        if data.empty:
            logger.warning("No rows with a valid ISIN found in %s -- check the "
                            "header row offset, AMFI sometimes shifts this between "
                            "scheme template versions.", self.path)

        data["market_value_inr_mm"] = pd.to_numeric(data["market_value_lacs"], errors="coerce") * 0.1
        fy = _fiscal_year_of(as_of_date)
        data["market_value_usd_mm"] = data["market_value_inr_mm"] * inr_to_usd_rate(fy)
        data["pct_of_holder_aum"] = pd.to_numeric(data["pct_net_assets"], errors="coerce")

        data["entity_id"] = "IN:" + data["isin"].astype(str)  # ISIN-keyed until reconciled to a ticker map
        data["market"] = Market.INDIA.value
        data["as_of_date"] = as_of_date.date().isoformat()
        data["holder_id"] = "AMFI:" + re.sub(r"[^A-Za-z0-9]+", "_", holder_name).upper()
        data["holder_name"] = holder_name
        data["holder_type"] = "mutual_fund"
        data["shares_held"] = pd.to_numeric(data["quantity"], errors="coerce")
        data["source"] = f"AMFI monthly disclosure: {self.path.split('/')[-1]}"
        data["source_confidence"] = 0.95  # regulator-mandated disclosure of actual holdings -- high confidence

        keep = [
            "entity_id", "market", "as_of_date", "holder_id", "holder_name", "holder_type",
            "shares_held", "market_value_usd_mm", "pct_of_holder_aum", "source", "source_confidence",
        ]
        return data[keep].reset_index(drop=True)
