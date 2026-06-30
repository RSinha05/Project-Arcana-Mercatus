"""
prince_engine.pas
====================
Combines Layer 1 (Virtu) component scores into one Prince Advantage Score
(PAS), 0-1, per (entity, period). Right now the only real component
wired up is virtu_equity's fundamentals/quality score (Ridge or GBM
percentile, 0-100, rescaled to 0-1 here). Institutional positioning and
insider components are defined in the schema below but will sit at
weight 0 / contribute nothing until those data sources actually exist
with enough coverage to trust -- see INTEGRATION_CONTRACT.md's open
question #1 on this exact point.

Per-source confidence decay, not one global half-life: this directly
implements INTEGRATION_CONTRACT.md's recommendation. Annual fundamentals,
monthly fund disclosures, and quarterly 13-F filings go stale at
genuinely different rates, and pretending otherwise either over-trusts
stale annual data or over-decays fresh monthly data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np


# Half-life, in days, per source family -- how long before a score's
# confidence weight decays to 50%. These are starting assumptions, not
# calibrated against realized predictive decay; revisit once enough
# history exists to actually measure how fast each source's signal fades.
SOURCE_HALF_LIFE_DAYS = {
    "fundamentals_annual": 270,        # a fiscal year's fundamentals are "current" for a while
    "institutional_monthly": 45,       # AMFI-style monthly disclosure
    "institutional_quarterly_13f": 60,  # 13-F: already ~45 days stale the day it's filed
    "insider": 30,                      # insider transactions are a fast-decaying signal
}

# Component weights for the equity PAS. Institutional/insider sit at 0
# until real, sufficiently-covered data exists for them -- see module
# docstring. Splitting them out now (rather than omitting them) means
# adding real weight later is a one-line config change, not a schema change.
EQUITY_PAS_WEIGHTS = {
    "fundamentals_quality": 1.0,
    "institutional_flow": 0.0,
    "insider": 0.0,
}


@dataclass(frozen=True)
class PASComponent:
    name: str
    raw_score_0_1: float
    source_family: str          # key into SOURCE_HALF_LIFE_DAYS
    as_of_date: date
    source_confidence: float    # 0-1, e.g. 0.35 for illustrative data, 0.97 for verified filings


@dataclass(frozen=True)
class PASResult:
    entity_id: str
    as_of_date: date
    pas_score_0_1: float
    component_contributions: dict[str, float]   # name -> weighted, decayed contribution
    effective_confidence: float                  # weighted avg of decayed confidences, for SignalValidator


def confidence_decay_factor(source_family: str, as_of_date: date, evaluation_date: date) -> float:
    half_life = SOURCE_HALF_LIFE_DAYS.get(source_family)
    if half_life is None:
        raise ValueError(f"Unknown source_family '{source_family}' -- add it to SOURCE_HALF_LIFE_DAYS "
                          f"explicitly rather than silently falling back to a default half-life.")
    age_days = (evaluation_date - as_of_date).days
    if age_days < 0:
        raise ValueError(f"as_of_date {as_of_date} is after evaluation_date {evaluation_date} -- "
                          f"a component can't be from the future.")
    return float(0.5 ** (age_days / half_life))


def compute_equity_pas(
    entity_id: str,
    components: list[PASComponent],
    evaluation_date: date,
    weights: dict[str, float] = None,
) -> PASResult:
    weights = weights or EQUITY_PAS_WEIGHTS
    contributions: dict[str, float] = {}
    weighted_sum = 0.0
    weight_total = 0.0
    confidence_weighted_sum = 0.0

    for comp in components:
        weight = weights.get(comp.name)
        if weight is None:
            raise ValueError(f"Component '{comp.name}' has no entry in the weights dict -- "
                              f"every component must be explicitly weighted (even if 0), "
                              f"never silently dropped.")
        if weight == 0:
            contributions[comp.name] = 0.0
            continue
        decay = confidence_decay_factor(comp.source_family, comp.as_of_date, evaluation_date)
        effective_confidence = comp.source_confidence * decay
        contribution = weight * comp.raw_score_0_1 * effective_confidence
        contributions[comp.name] = contribution
        weighted_sum += contribution
        weight_total += weight * effective_confidence
        confidence_weighted_sum += weight * effective_confidence

    pas_score = weighted_sum / weight_total if weight_total > 0 else 0.0
    effective_confidence = confidence_weighted_sum / sum(weights.values()) if sum(weights.values()) else 0.0

    return PASResult(
        entity_id=entity_id,
        as_of_date=evaluation_date,
        pas_score_0_1=float(np.clip(pas_score, 0.0, 1.0)),
        component_contributions=contributions,
        effective_confidence=float(np.clip(effective_confidence, 0.0, 1.0)),
    )
