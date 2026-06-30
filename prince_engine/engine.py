"""
prince_engine.engine
=======================
PrinceEngine: orchestrates Layer 1 (PAS, fed by virtu_equity) -> Layer 2
(regime) -> Layer 3 (signal modules) -> Layer 4 (sizing, validation,
journaling) for one evaluation date across a panel of entities.

This is genuinely new code, not a continuation of a previous session's
prince_engine.py -- that file doesn't exist in this sandbox (a fresh
session has no access to it; this project's memory describes it but the
actual source was never uploaded here). This orchestrator was built to
match the documented 4-layer architecture and to actually consume
virtu_equity's real output, but it has not been reconciled line-for-line
against whatever the original prince_engine.py contains. Treat this as
"Phase 6 done for real, from the virtu_equity side," not as a drop-in
replacement for a file this session never saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from prince_engine.journal import DecisionJournal
from prince_engine.pas import PASComponent, PASResult, compute_equity_pas
from prince_engine.portfolio import PortfolioManager, PositionSize
from prince_engine.regime import GaussianHMMRegimeDetector, RegimeState
from prince_engine.signals import ContraryModule, Direction, LiquidityTrapModule, MomentumModule, TradeHypothesis
from prince_engine.validator import PipelineHealthMonitor, SignalValidator


@dataclass(frozen=True)
class EngineCycleResult:
    evaluation_date: date
    current_regime: RegimeState
    hypotheses: list[TradeHypothesis]
    journal_rows: list[dict]
    health: dict


class PrinceEngine:
    def __init__(
        self,
        portfolio_manager: PortfolioManager | None = None,
        journal: DecisionJournal | None = None,
    ):
        self.portfolio_manager = portfolio_manager or PortfolioManager()
        self.journal = journal or DecisionJournal()
        self.validator = SignalValidator()
        self.regime_detector = GaussianHMMRegimeDetector()
        self.contrary = ContraryModule()
        self.momentum = MomentumModule()
        self.liquidity_trap = LiquidityTrapModule()
        self.health = PipelineHealthMonitor()

    def run_cycle(
        self,
        scored_panel: pd.DataFrame,
        regime_return_series: np.ndarray,
        evaluation_date: date,
        institutional_flow_by_entity: dict[str, float] | None = None,
        score_column: str = "ridge_score_0_100",
        confidence_column: str = "source_confidence",
        as_of_column: str = "fiscal_period_end",
    ) -> EngineCycleResult:
        institutional_flow_by_entity = institutional_flow_by_entity or {}

        # --- Layer 2: regime ---
        regime_result = self.regime_detector.fit(regime_return_series)
        current_regime = self.regime_detector.predict_current_state(regime_return_series)
        self.health.record("regime_fit", n_records_out=len(regime_result.states))

        hypotheses: list[TradeHypothesis] = []
        journal_rows: list[dict] = []
        n_pas_computed = 0

        for _, row in scored_panel.iterrows():
            entity_id = row["entity_id"]
            raw_score_0_100 = row[score_column]
            if pd.isna(raw_score_0_100):
                continue

            # --- Layer 1: PAS (fundamentals component only -- see pas.py docstring) ---
            as_of = pd.to_datetime(row[as_of_column]).date()
            component = PASComponent(
                name="fundamentals_quality",
                raw_score_0_1=float(raw_score_0_100) / 100.0,
                source_family="fundamentals_annual",
                as_of_date=as_of,
                source_confidence=float(row[confidence_column]),
            )
            pas_result = compute_equity_pas(entity_id, [component], evaluation_date)
            n_pas_computed += 1

            # --- Layer 3: signals, gated by current regime ---
            inst_flow = institutional_flow_by_entity.get(entity_id)
            candidates = [
                self.contrary.generate(entity_id, pas_result.pas_score_0_1, current_regime),
                self.momentum.generate(entity_id, pas_result.pas_score_0_1, current_regime),
                self.liquidity_trap.generate(entity_id, pas_result.pas_score_0_1, inst_flow, current_regime),
            ]

            for hypothesis in candidates:
                if hypothesis is None:
                    continue
                hypotheses.append(hypothesis)

                # --- Layer 4: size, validate, journal ---
                position = self.portfolio_manager.size_position(hypothesis)
                validation = self.validator.validate(pas_result, position, evaluation_date)
                self.journal.record(hypothesis, pas_result, position, validation, evaluation_date)

        self.health.record("pas_computation", n_records_out=n_pas_computed)
        self.health.record("signal_generation", n_records_out=len(hypotheses))

        return EngineCycleResult(
            evaluation_date=evaluation_date,
            current_regime=current_regime,
            hypotheses=hypotheses,
            journal_rows=self.journal.fetch_all(),
            health=self.health.report(),
        )
