"""
prince_engine.validator
==========================
SignalValidator: the hard/soft gate between a TradeHypothesis+PositionSize
and anything actually reaching the decision journal. Implements
INTEGRATION_CONTRACT.md's specific recommendation: hard-reject any signal
built on source_confidence < 0.5, so a demo/illustrative data source can
never silently produce a live-looking signal.

PipelineHealthMonitor: tracks whether each upstream stage (fundamentals
load, PAS computation, regime fit, signal generation) actually ran and
produced output this cycle, so a silent upstream failure shows up as a
health-check failure rather than a quietly empty signal list that looks
the same as "no opportunities today."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from prince_engine.pas import PASResult
from prince_engine.portfolio import PositionSize


class RejectionReason(str, Enum):
    LOW_SOURCE_CONFIDENCE = "low_source_confidence"
    ZERO_SIZED_POSITION = "zero_sized_position"
    STALE_AS_OF_DATE = "stale_as_of_date"


@dataclass(frozen=True)
class ValidationResult:
    entity_id: str
    accepted: bool
    rejection_reason: RejectionReason | None
    detail: str


class SignalValidator:
    MIN_SOURCE_CONFIDENCE = 0.5     # INTEGRATION_CONTRACT.md's explicit recommendation
    MAX_STALENESS_DAYS = 400         # generous, since annual fundamentals are the slowest source today

    def validate(
        self, pas_result: PASResult, position: PositionSize, evaluation_date: date,
    ) -> ValidationResult:
        if pas_result.effective_confidence < self.MIN_SOURCE_CONFIDENCE:
            return ValidationResult(
                pas_result.entity_id, accepted=False, rejection_reason=RejectionReason.LOW_SOURCE_CONFIDENCE,
                detail=(f"effective_confidence={pas_result.effective_confidence:.2f} < "
                        f"{self.MIN_SOURCE_CONFIDENCE} -- e.g. illustrative-data-derived scores "
                        f"are hard-blocked from here, by design."),
            )
        if position.capped_pct_of_capital <= 0:
            return ValidationResult(
                pas_result.entity_id, accepted=False, rejection_reason=RejectionReason.ZERO_SIZED_POSITION,
                detail="Kelly sizing produced a zero/negative position -- nothing to act on.",
            )
        age_days = (evaluation_date - pas_result.as_of_date).days
        if age_days > self.MAX_STALENESS_DAYS:
            return ValidationResult(
                pas_result.entity_id, accepted=False, rejection_reason=RejectionReason.STALE_AS_OF_DATE,
                detail=f"PAS as_of_date is {age_days} days old, exceeding {self.MAX_STALENESS_DAYS}.",
            )
        return ValidationResult(pas_result.entity_id, accepted=True, rejection_reason=None, detail="OK")


@dataclass
class StageHealth:
    stage_name: str
    ran: bool = False
    n_records_out: int = 0
    error: str | None = None


class PipelineHealthMonitor:
    def __init__(self):
        self._stages: dict[str, StageHealth] = {}

    def record(self, stage_name: str, n_records_out: int, error: str | None = None) -> None:
        self._stages[stage_name] = StageHealth(stage_name, ran=True, n_records_out=n_records_out, error=error)

    def is_healthy(self, expected_stages: list[str]) -> bool:
        for stage in expected_stages:
            health = self._stages.get(stage)
            if health is None or not health.ran or health.error is not None:
                return False
            if health.n_records_out == 0:
                return False   # a stage that "ran" but produced nothing is exactly the silent-failure case this guards against
        return True

    def report(self) -> dict[str, StageHealth]:
        return dict(self._stages)
