"""
virtu_equity.loaders.base
==========================
Every market-specific loader implements this interface so the rest of the
pipeline (features, models, validation) never branches on "which market am
I looking at". Add a new market by writing one new loader, not by touching
five other files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging

import pandas as pd

from virtu_equity.schema import FUNDAMENTALS_COLUMNS, POSITIONING_COLUMNS

logger = logging.getLogger("virtu_equity.loaders")


class FundamentalsLoader(ABC):
    """Returns a tidy long-format DataFrame: one row per (entity, fiscal_year)."""

    market_name: str = "UNKNOWN"

    @abstractmethod
    def load(self) -> pd.DataFrame:
        ...

    def load_validated(self) -> pd.DataFrame:
        df = self.load()
        missing = set(FUNDAMENTALS_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"{self.__class__.__name__} produced a frame missing required "
                f"columns: {sorted(missing)}. Every loader must emit the full "
                f"FundamentalsRow schema (use None for fields it can't fill)."
            )
        n_dupe = df.duplicated(subset=["entity_id", "fiscal_year"]).sum()
        if n_dupe:
            raise ValueError(
                f"{self.__class__.__name__} produced {n_dupe} duplicate "
                f"(entity_id, fiscal_year) rows -- panel keys must be unique."
            )
        logger.info(
            "%s: loaded %d rows, %d entities, fiscal years %s-%s",
            self.market_name, len(df), df["entity_id"].nunique(),
            df["fiscal_year"].min() if len(df) else "n/a",
            df["fiscal_year"].max() if len(df) else "n/a",
        )
        return df[FUNDAMENTALS_COLUMNS]


class PositioningLoader(ABC):
    """Returns a tidy long-format DataFrame: one row per (entity, holder, as_of_date)."""

    market_name: str = "UNKNOWN"

    @abstractmethod
    def load(self) -> pd.DataFrame:
        ...

    def load_validated(self) -> pd.DataFrame:
        df = self.load()
        missing = set(POSITIONING_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"{self.__class__.__name__} produced a frame missing required "
                f"columns: {sorted(missing)}."
            )
        logger.info(
            "%s: loaded %d positioning rows across %d holders, %d entities",
            self.market_name, len(df),
            df["holder_id"].nunique() if len(df) else 0,
            df["entity_id"].nunique() if len(df) else 0,
        )
        return df[POSITIONING_COLUMNS]
