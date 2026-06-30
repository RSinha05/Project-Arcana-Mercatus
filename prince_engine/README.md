# prince_engine

The actual 4-layer trading engine backend, built and run end-to-end this
session. **Important context:** this project's memory describes a prior
session having built a `prince_engine.py` v0.2 with a 68-test suite -- that
file was never uploaded to this session, so this is a fresh implementation
against the same documented architecture, not a continuation of that
exact file. Treat the two as parallel until reconciled.

## Quick start

```bash
cd arcana_mercatus
python -m pytest tests/test_engine_regime.py tests/test_engine_layers.py -v   # 15 tests
python3 -c "
from datetime import date
import numpy as np
from virtu_equity.pipeline import run as run_virtu_equity
from prince_engine.engine import PrinceEngine

panel = run_virtu_equity()['model_table']
latest = panel[panel['fiscal_year'] == panel['fiscal_year'].max()]
engine = PrinceEngine()
result = engine.run_cycle(latest, np.random.default_rng(0).normal(0, 0.02, 200), date.today())
print(result.current_regime, len(result.hypotheses), 'hypotheses')
"
```

## Structure

```
prince_engine/
  regime.py      Layer 2 (Fortuna): 3-state Gaussian HMM, with the explicit
                 mean-seeding fix (prevents state collapse on noisy financial
                 returns -- carried over from this project's documented prior learnings)
  pas.py         Layer 1 combiner: Prince Advantage Score, per-source confidence
                 decay (different half-life for annual fundamentals vs. monthly
                 institutional disclosures vs. 13-F filings, per INTEGRATION_CONTRACT.md)
  signals.py     Layer 3: ContraryModule (sentiment_extreme only), MomentumModule
                 (trending only), LiquidityTrapModule (regime-agnostic by design)
  portfolio.py   Layer 4, sizing: fractional Kelly, hard position cap
  validator.py   Layer 4, gating: hard-rejects source_confidence < 0.5
                 (INTEGRATION_CONTRACT.md's explicit recommendation) + PipelineHealthMonitor
  journal.py     Decision journal -- SQLite today, with a
                 to_supabase_insert_payload() showing the exact migration path
  engine.py      Orchestrator wiring all four layers together
```

## What's real vs. demonstrated-on-synthetic-data, explicitly

**Real, on real data:** Layer 1 (PAS) is computed from virtu_equity's actual
scored panel (376 real entity-years from the illustrative NIFTY50 workbook,
plus 6 verified PSU tickers loaded separately -- not yet merged into the
same scored panel virtu_equity's modeling step consumes; that merge is the
clearest next step). Layer 4's validator, sizing, and journal all ran for
real against that real PAS output.

**Demonstrated, but on synthetic input:** Layer 2 (regime detection). A
3-state HMM needs a real, reasonably long, reasonably high-frequency return
series to mean anything. virtu_equity only has annual fundamentals (10
points per entity), and real NIFTY index price history wasn't fetchable
this session (NSE/investing.com/Yahoo's history pages are all behind
JS-rendered download buttons, unlike screener.in's static pages or SEC
EDGAR's public API). `regime.py` is tested and proven correct against
synthetic series with engineered regime structure; it has not detected a
real market regime yet. Swapping in a real series requires no code change,
only a different input array.

## The one result worth highlighting

Running the full cycle against virtu_equity's real (illustrative-source)
scored panel generated 27 trade hypotheses -- and the SignalValidator
correctly hard-rejected **all 27** of them, every single one, for
`low_source_confidence` (the illustrative dataset's 0.35 confidence is
below the 0.5 floor). That is the validator doing exactly its job: an
admittedly-illustrative data source cannot produce a signal the engine
would actually act on. The 6 verified PSU tickers (source_confidence 0.90)
would clear that bar -- but they aren't in the same scored panel yet
(see "next step" above), so this session didn't get to see an accepted
signal end-to-end. That's an honest gap, not a hidden one.

## Known gaps, same spirit as everything else in this project

- ATR-based stops: not implemented. Needs daily high/low/close price
  series this project doesn't have for any entity yet.
- Insider data: not wired in (weight 0 in `pas.py`'s `EQUITY_PAS_WEIGHTS`).
- Institutional flow: wired into `LiquidityTrapModule`'s interface, but
  only 6 entities have any real institutional data (1 fund, 1 month) --
  nowhere near enough to trust as a real signal yet.
- Cross-market correlation, multi-region regime detection: not started
  (no US/Europe data flows into this engine yet).
