"""
prince_engine.portfolio
==========================
Layer 4, sizing half: fractional Kelly position sizing from a
TradeHypothesis's conviction, treated as a rough win-probability proxy.

Deliberately conservative defaults (kelly_fraction=0.25, max position
cap) -- full Kelly is well known to be too aggressive for real capital
given any estimation error in the win-probability input, and conviction
scores here are a heuristic, not a calibrated probability. ATR-based
stops are NOT implemented in this module: that needs daily high/low/close
price series this project doesn't have for any entity yet (virtu_equity
only has annual fundamentals and one institutional snapshot). The
interface below accepts an optional atr value so wiring real price data
in later is additive, not a rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass

from prince_engine.signals import Direction, TradeHypothesis


@dataclass(frozen=True)
class PositionSize:
    entity_id: str
    direction: Direction
    kelly_fraction_applied: float
    raw_kelly_pct_of_capital: float
    capped_pct_of_capital: float
    stop_distance_pct: float | None   # None until real ATR/price data exists
    rationale: str


class PortfolioManager:
    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_pct: float = 0.05,
        assumed_payoff_ratio: float = 1.5,
    ):
        """
        kelly_fraction: how much of "full Kelly" to actually take (0.25 = quarter-Kelly).
        max_position_pct: hard cap on any single position as % of capital, regardless of Kelly output.
        assumed_payoff_ratio: average win size / average loss size, used in the Kelly formula
            below. This is a portfolio-level assumption pending real trade-level payoff
            statistics; revisit once enough realized trades exist to estimate it empirically
            instead of assuming it.
        """
        self.kelly_fraction = kelly_fraction
        self.max_position_pct = max_position_pct
        self.assumed_payoff_ratio = assumed_payoff_ratio

    def size_position(self, hypothesis: TradeHypothesis, atr_pct: float | None = None) -> PositionSize:
        if hypothesis.direction == Direction.FLAT:
            return PositionSize(
                hypothesis.entity_id, Direction.FLAT, self.kelly_fraction, 0.0, 0.0,
                stop_distance_pct=None, rationale="Flat signal -- no position.",
            )

        # Kelly criterion: f* = p - (1-p)/b, where p = win probability (proxied here by
        # conviction), b = payoff ratio. Conviction is a heuristic 0-1 signal-strength
        # score, NOT a calibrated win probability -- treating it as one is a known
        # simplification, flagged here rather than dressed up as more rigorous than it is.
        p = hypothesis.conviction_0_1
        b = self.assumed_payoff_ratio
        raw_kelly = p - (1 - p) / b
        raw_kelly = max(0.0, raw_kelly)  # never size a position the formula says is negative-edge

        applied = raw_kelly * self.kelly_fraction
        capped = min(applied, self.max_position_pct)

        rationale = (
            f"conviction={p:.2f}, payoff_ratio={b:.2f} -> raw_kelly={raw_kelly:.3f}, "
            f"{self.kelly_fraction:.0%}-Kelly={applied:.3f}, capped to {capped:.3f} "
            f"(max_position_pct={self.max_position_pct:.2%})"
        )
        return PositionSize(
            hypothesis.entity_id, hypothesis.direction, self.kelly_fraction,
            raw_kelly_pct_of_capital=raw_kelly, capped_pct_of_capital=capped,
            stop_distance_pct=atr_pct, rationale=rationale,
        )
