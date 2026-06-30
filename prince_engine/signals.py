"""
prince_engine.signals
========================
Layer 3: signal generation. Three modules, each gated to the regime
state(s) where its underlying logic actually makes sense -- this gating
is the whole point of having Layer 2 upstream of Layer 3 at all.

  - ContraryModule: fade extreme PAS readings, but ONLY in
    sentiment_extreme regimes (a contrarian bet on a trending regime is
    fighting a real trend, not fading noise).
  - MomentumModule: follow high-PAS names, but ONLY in trending regimes
    (momentum in a noise regime is mostly trading transaction costs).
  - LiquidityTrapModule: flag names where PAS and institutional flow
    direction disagree -- a structural warning, not regime-gated, because
    a liquidity trap (smart money quietly exiting a name retail still
    rates highly) is a risk to flag in any regime.

Each module returns a TradeHypothesis, not an order -- sizing and
execution are Layer 4's job (portfolio.py), kept deliberately separate
so a signal's reasoning is auditable independent of how big a bet it
became.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from prince_engine.regime import RegimeState


class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass(frozen=True)
class TradeHypothesis:
    entity_id: str
    module: str
    direction: Direction
    conviction_0_1: float       # how strong the signal is, independent of position sizing
    regime_at_signal: RegimeState
    rationale: str


class ContraryModule:
    name = "ContraryModule"
    ELIGIBLE_REGIMES = {RegimeState.SENTIMENT_EXTREME}
    EXTREME_HIGH = 0.85
    EXTREME_LOW = 0.15

    def generate(self, entity_id: str, pas_score_0_1: float, regime: RegimeState) -> TradeHypothesis | None:
        if regime not in self.ELIGIBLE_REGIMES:
            return None
        if pas_score_0_1 >= self.EXTREME_HIGH:
            return TradeHypothesis(
                entity_id, self.name, Direction.SHORT,
                conviction_0_1=min(1.0, (pas_score_0_1 - self.EXTREME_HIGH) / (1 - self.EXTREME_HIGH)),
                regime_at_signal=regime,
                rationale=f"PAS {pas_score_0_1:.2f} is extreme-high in a sentiment_extreme regime -- fade it.",
            )
        if pas_score_0_1 <= self.EXTREME_LOW:
            return TradeHypothesis(
                entity_id, self.name, Direction.LONG,
                conviction_0_1=min(1.0, (self.EXTREME_LOW - pas_score_0_1) / self.EXTREME_LOW),
                regime_at_signal=regime,
                rationale=f"PAS {pas_score_0_1:.2f} is extreme-low in a sentiment_extreme regime -- fade it.",
            )
        return None


class MomentumModule:
    name = "MomentumModule"
    ELIGIBLE_REGIMES = {RegimeState.TRENDING}
    HIGH_THRESHOLD = 0.70
    LOW_THRESHOLD = 0.30

    def generate(self, entity_id: str, pas_score_0_1: float, regime: RegimeState) -> TradeHypothesis | None:
        if regime not in self.ELIGIBLE_REGIMES:
            return None
        if pas_score_0_1 >= self.HIGH_THRESHOLD:
            return TradeHypothesis(
                entity_id, self.name, Direction.LONG,
                conviction_0_1=min(1.0, (pas_score_0_1 - self.HIGH_THRESHOLD) / (1 - self.HIGH_THRESHOLD)),
                regime_at_signal=regime,
                rationale=f"PAS {pas_score_0_1:.2f} is high in a trending regime -- follow it.",
            )
        if pas_score_0_1 <= self.LOW_THRESHOLD:
            return TradeHypothesis(
                entity_id, self.name, Direction.SHORT,
                conviction_0_1=min(1.0, (self.LOW_THRESHOLD - pas_score_0_1) / self.LOW_THRESHOLD),
                regime_at_signal=regime,
                rationale=f"PAS {pas_score_0_1:.2f} is low in a trending regime -- follow it down.",
            )
        return None


class LiquidityTrapModule:
    """Not regime-gated on purpose -- see module docstring."""
    name = "LiquidityTrapModule"
    DISAGREEMENT_THRESHOLD = 0.35

    def generate(
        self, entity_id: str, pas_score_0_1: float, institutional_flow_score_0_1: float | None,
        regime: RegimeState,
    ) -> TradeHypothesis | None:
        if institutional_flow_score_0_1 is None:
            return None  # no institutional data for this entity yet -- nothing to compare against
        disagreement = pas_score_0_1 - institutional_flow_score_0_1
        if abs(disagreement) < self.DISAGREEMENT_THRESHOLD:
            return None
        direction = Direction.SHORT if disagreement > 0 else Direction.LONG
        return TradeHypothesis(
            entity_id, self.name, direction,
            conviction_0_1=min(1.0, abs(disagreement)),
            regime_at_signal=regime,
            rationale=(
                f"PAS ({pas_score_0_1:.2f}) and institutional flow ({institutional_flow_score_0_1:.2f}) "
                f"disagree by {disagreement:+.2f} -- possible liquidity trap."
            ),
        )
