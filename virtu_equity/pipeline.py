"""
virtu_equity.pipeline
========================
End-to-end run: load -> engineer features -> walk-forward validate two
candidate models -> compare against a naive single-factor baseline ->
build the final composite percentile score -> attach what institutional
positioning data is currently available.

Run with: python -m virtu_equity.pipeline
"""

from __future__ import annotations

import logging

import pandas as pd

from virtu_equity.entity_mapping import isin_entity_to_ticker_entity
from virtu_equity.features.engineering import (
    FEATURE_COLUMNS,
    assemble_model_table,
    build_fundamentals_feature_panel,
    compute_institutional_flow,
    compute_institutional_snapshot_features,
)
from virtu_equity.loaders.india_fundamentals import IndiaNifty50FundamentalsLoader
from virtu_equity.loaders.india_institutional import AmfiMonthlyDisclosureLoader
from virtu_equity.models.baseline import RidgeFactorModel
from virtu_equity.models.gbm import GBMFactorModel
from virtu_equity.models.scoring import evaluate_against_naive_baseline, run_walk_forward_evaluation, to_percentile_score
from virtu_equity.validation.walk_forward import WalkForwardMode

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("virtu_equity.pipeline")

FUNDAMENTALS_PATH = "/mnt/user-data/uploads/NIFTY50_10Year_Dataset.xlsx"
AMFI_FUND_PATH = "/mnt/user-data/uploads/ADITYA_BIRLA_SUN_LIFE_PSU_EQUITY_FUND.xlsx"
TARGET_COLUMN = "forward_return_1y"


def run() -> dict:
    logger.info("== Phase 2: load raw data ==")
    raw_fundamentals = IndiaNifty50FundamentalsLoader(FUNDAMENTALS_PATH).load_validated()
    raw_positioning = AmfiMonthlyDisclosureLoader(AMFI_FUND_PATH).load_validated()

    logger.info("== Phase 4: feature engineering ==")
    feature_panel = build_fundamentals_feature_panel(raw_fundamentals)
    model_table = assemble_model_table(feature_panel)

    institutional_snapshot = compute_institutional_snapshot_features(raw_positioning)
    institutional_flow = compute_institutional_flow(raw_positioning)  # expected empty: only 1 month loaded
    raw_positioning = raw_positioning.copy()
    raw_positioning["mapped_entity_id"] = raw_positioning["entity_id"].apply(isin_entity_to_ticker_entity)
    n_reconciled = raw_positioning["mapped_entity_id"].notna().sum()
    logger.info(
        "Institutional positioning: %d holdings loaded, %d reconciled to a NIFTY50 "
        "fundamentals entity_id via the curated ISIN map, %d flow observations "
        "(expected 0 with a single fund-month loaded).",
        len(raw_positioning), n_reconciled, len(institutional_flow),
    )

    logger.info("== Phase 5: walk-forward model evaluation ==")
    ridge_per_year, ridge_oos = run_walk_forward_evaluation(
        model_table, FEATURE_COLUMNS, TARGET_COLUMN, lambda: RidgeFactorModel(alpha=2.0),
        mode=WalkForwardMode.ANCHORED,
    )
    gbm_per_year, gbm_oos = run_walk_forward_evaluation(
        model_table, FEATURE_COLUMNS, TARGET_COLUMN, lambda: GBMFactorModel(),
        mode=WalkForwardMode.ANCHORED,
    )
    naive_baseline = evaluate_against_naive_baseline(model_table, TARGET_COLUMN)

    model_table = model_table.copy()
    model_table["ridge_score_0_100"] = to_percentile_score(ridge_oos, model_table["fiscal_year"])
    model_table["gbm_score_0_100"] = to_percentile_score(gbm_oos, model_table["fiscal_year"])

    from virtu_equity.validation.metrics import summarize_ic_series
    results = {
        "raw_fundamentals": raw_fundamentals,
        "raw_positioning": raw_positioning,
        "model_table": model_table,
        "ridge_per_year": ridge_per_year,
        "gbm_per_year": gbm_per_year,
        "ridge_summary": summarize_ic_series(ridge_per_year.set_index("test_year")["ic"]),
        "gbm_summary": summarize_ic_series(gbm_per_year.set_index("test_year")["ic"]),
        "naive_baseline_summary": naive_baseline,
        "institutional_snapshot": institutional_snapshot,
        "institutional_flow": institutional_flow,
    }
    return results


if __name__ == "__main__":
    out = run()
    print("\n=== Ridge walk-forward results, by held-out fiscal year ===")
    print(out["ridge_per_year"].to_string(index=False))
    print("\n=== GBM walk-forward results, by held-out fiscal year ===")
    print(out["gbm_per_year"].to_string(index=False))
    print("\n=== Summary: Ridge ===", out["ridge_summary"])
    print("=== Summary: GBM ===", out["gbm_summary"])
    print("=== Naive single-factor (sector-relative PE) baseline ===", out["naive_baseline_summary"])
