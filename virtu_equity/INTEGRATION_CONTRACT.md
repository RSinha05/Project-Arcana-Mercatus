# Phase 6 -- Integration contract with Prince Engine Layer 1 (Virtu)

This package was built standalone (no access to `prince_engine.py` or the
actual `PortfolioManager` / `SignalValidator` source in this session), so
this is a **contract proposal**, not a reconciled integration -- check it
against the real classes before wiring anything together.

## What this package exposes to the rest of Prince Engine

```python
from virtu_equity.pipeline import run

results = run()
# results["model_table"] -- one row per (entity_id, fiscal_year), columns include
#   ridge_score_0_100, gbm_score_0_100   <- candidate Equity PAS sub-scores
#   source_confidence (0.35 for the illustrative workbook; raise once verified
#       data replaces it -- this should feed PAS confidence-decay directly)
```

## Where this fits in the existing four-layer architecture

**Layer 1 / Virtu** -- this *is* an equity-market intelligence-gathering
module: it produces a `*_score_0_100` per (entity, fiscal_year) the same
way the existing PAS produces a score per asset. It should be assembled
into the equity PAS the same way institutional positioning (45%) and
insider data (35%) already are -- but note the analogous "insider" data
source for India (SAST/SEBI insider disclosures) and for the US (Form 4,
also reachable via `edgartools`) is **not yet built** in this package;
only the fundamentals/quality side and a thin institutional-positioning
slice exist so far.

**Open design questions to resolve against the real codebase, in order of
how much they'd change existing code:**

1. **Confidence decay half-life.** The existing PAS staleness model
   presumably assumes a roughly uniform refresh cadence. This package's
   three data families refresh on three different cadences: AMFI monthly
   (high frequency, ~5 day lag), 13-F quarterly (~45 day filing lag),
   annual fundamentals (refreshes once a fiscal year closes). A single
   half-life constant across all three will either decay the slow-moving
   fundamentals signal too aggressively or treat genuinely stale 13-F data
   as fresh. Recommend a per-source half-life, keyed by the `source`
   column already present on every row.

2. **Regime detection scope.** The existing 3-state Gaussian HMM was
   presumably trained on one market's regime history. India, the US, and
   Europe will not be in the same regime at the same time (and Europe may
   not have a clean regime signal at all without a positioning-data
   substitute -- see `loaders/europe_stoxx.py`). Does each market get its
   own HMM instance, or does a single regime feed condition all three with
   per-market overrides? This determines whether Layer 2 needs to change
   at all, or just needs to be instantiated three times.

3. **PortfolioManager correlation dampening.** Once more than one market
   is live, equity positions across India/US/Europe will have their own
   cross-market correlation structure (largely driven by global risk
   sentiment, not idiosyncratic fundamentals). Whatever correlation matrix
   `PortfolioManager` currently uses for dampening needs an entity_id
   namespace that already distinguishes `IN:`, `US:`, `EU:` prefixes (built
   into `schema.py` here), but the matrix itself needs cross-market
   covariance estimates this package does not yet produce.

4. **SignalValidator hard/soft checks.** This package's `source_confidence`
   column (0.35 illustrative / 0.95 real AMFI filing / 0.97 planned for
   verified EDGAR data) is a natural input to a soft-confidence check;
   recommend a hard-rejection rule of "do not act on any equity score
   computed from a row with source_confidence < 0.5" until the
   illustrative workbook is replaced, so a demo data source can never
   silently produce a live signal.

## What is NOT in this package yet (explicitly, not by omission)

- Insider-trading data, for any market.
- Any signal module consuming the equity score (ContraryModule /
  MomentumModule / LiquidityTrapModule integration is unstarted).
- Real US or European data -- `loaders/us_edgar.py` and
  `loaders/europe_stoxx.py` are architecturally complete against the same
  interface but cannot execute in this sandbox (see README.md) and have
  never been run against a live API.
- Any execution/sizing logic -- this package stops at a 0-100 score per
  entity-period, the same boundary PAS already sits at.
