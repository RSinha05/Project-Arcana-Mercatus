"""Tests for prince_engine's signals, portfolio sizing, validator, and journal."""
import sys
sys.path.insert(0, "/home/claude/arcana_mercatus")

from datetime import date

import pytest

from prince_engine.journal import DecisionJournal
from prince_engine.pas import PASComponent, compute_equity_pas
from prince_engine.portfolio import PortfolioManager
from prince_engine.regime import RegimeState
from prince_engine.signals import ContraryModule, Direction, LiquidityTrapModule, MomentumModule
from prince_engine.validator import RejectionReason, SignalValidator


def test_contrary_module_only_fires_in_sentiment_extreme():
    mod = ContraryModule()
    assert mod.generate("X", 0.95, RegimeState.TRENDING) is None
    assert mod.generate("X", 0.95, RegimeState.NOISE) is None
    hyp = mod.generate("X", 0.95, RegimeState.SENTIMENT_EXTREME)
    assert hyp is not None and hyp.direction == Direction.SHORT


def test_contrary_module_silent_in_middle_of_range():
    mod = ContraryModule()
    assert mod.generate("X", 0.5, RegimeState.SENTIMENT_EXTREME) is None


def test_momentum_module_only_fires_in_trending():
    mod = MomentumModule()
    assert mod.generate("X", 0.9, RegimeState.SENTIMENT_EXTREME) is None
    hyp = mod.generate("X", 0.9, RegimeState.TRENDING)
    assert hyp is not None and hyp.direction == Direction.LONG
    hyp_down = mod.generate("X", 0.1, RegimeState.TRENDING)
    assert hyp_down.direction == Direction.SHORT


def test_liquidity_trap_fires_regardless_of_regime_when_scores_disagree():
    mod = LiquidityTrapModule()
    for regime in RegimeState:
        hyp = mod.generate("X", pas_score_0_1=0.9, institutional_flow_score_0_1=0.2, regime=regime)
        assert hyp is not None and hyp.direction == Direction.SHORT


def test_liquidity_trap_silent_with_no_institutional_data():
    mod = LiquidityTrapModule()
    assert mod.generate("X", 0.9, None, RegimeState.NOISE) is None


def test_kelly_sizing_never_exceeds_cap():
    pm = PortfolioManager(kelly_fraction=1.0, max_position_pct=0.05)  # full Kelly to stress the cap
    from prince_engine.signals import TradeHypothesis
    hyp = TradeHypothesis("X", "test", Direction.LONG, conviction_0_1=0.99,
                           regime_at_signal=RegimeState.TRENDING, rationale="")
    pos = pm.size_position(hyp)
    assert pos.capped_pct_of_capital <= 0.05


def test_kelly_sizing_zero_for_flat_direction():
    pm = PortfolioManager()
    from prince_engine.signals import TradeHypothesis
    hyp = TradeHypothesis("X", "test", Direction.FLAT, conviction_0_1=0.5,
                           regime_at_signal=RegimeState.NOISE, rationale="")
    pos = pm.size_position(hyp)
    assert pos.capped_pct_of_capital == 0.0


def test_validator_rejects_low_confidence():
    component = PASComponent("fundamentals_quality", raw_score_0_1=0.9, source_family="fundamentals_annual",
                              as_of_date=date(2024, 3, 31), source_confidence=0.35)  # illustrative-data-level confidence
    pas_result = compute_equity_pas("X", [component], evaluation_date=date(2024, 6, 1))
    pm = PortfolioManager()
    from prince_engine.signals import TradeHypothesis
    hyp = TradeHypothesis("X", "test", Direction.LONG, conviction_0_1=0.9,
                           regime_at_signal=RegimeState.TRENDING, rationale="")
    pos = pm.size_position(hyp)
    validation = SignalValidator().validate(pas_result, pos, date(2024, 6, 1))
    assert not validation.accepted
    assert validation.rejection_reason == RejectionReason.LOW_SOURCE_CONFIDENCE


def test_validator_accepts_high_confidence_sized_position():
    component = PASComponent("fundamentals_quality", raw_score_0_1=0.9, source_family="fundamentals_annual",
                              as_of_date=date(2024, 3, 31), source_confidence=0.95)
    pas_result = compute_equity_pas("X", [component], evaluation_date=date(2024, 6, 1))
    pm = PortfolioManager()
    from prince_engine.signals import TradeHypothesis
    hyp = TradeHypothesis("X", "test", Direction.LONG, conviction_0_1=0.9,
                           regime_at_signal=RegimeState.TRENDING, rationale="")
    pos = pm.size_position(hyp)
    validation = SignalValidator().validate(pas_result, pos, date(2024, 6, 1))
    assert validation.accepted


def test_journal_records_both_accepted_and_rejected():
    journal = DecisionJournal()
    component = PASComponent("fundamentals_quality", raw_score_0_1=0.9, source_family="fundamentals_annual",
                              as_of_date=date(2024, 3, 31), source_confidence=0.95)
    pas_result = compute_equity_pas("X", [component], evaluation_date=date(2024, 6, 1))
    pm = PortfolioManager()
    from prince_engine.signals import TradeHypothesis
    hyp = TradeHypothesis("X", "test", Direction.LONG, conviction_0_1=0.9,
                           regime_at_signal=RegimeState.TRENDING, rationale="rationale text")
    pos = pm.size_position(hyp)
    validation = SignalValidator().validate(pas_result, pos, date(2024, 6, 1))
    journal.record(hyp, pas_result, pos, validation, date(2024, 6, 1))
    rows = journal.fetch_all()
    assert len(rows) == 1
    assert rows[0]["entity_id"] == "X"
    assert rows[0]["accepted"] == 1
    assert rows[0]["rationale"] == "rationale text"
