# virtu_equity

Equity fundamentals + institutional-positioning data layer, built per the
phased execution plan: India implemented and run end-to-end on the real
uploaded files, US/Europe architected against the same interfaces but
network-gated, walk-forward validated honestly, integration contract
written for Prince Engine's Layer 1.

## Quick start

```bash
cd arcana_mercatus
python -m virtu_equity.pipeline          # runs the full India pipeline, prints results
python -m pytest tests/ -v               # 16 tests: schema, no-leakage, metrics, a real bug regression
```

Outputs land in `virtu_equity/outputs/`:
- `Equity_Quality_Positioning_Score.xlsx` -- methodology note, walk-forward
  results, full scored panel, institutional positioning snapshot
- `walk_forward_validation.png` -- IC and quintile-spread chart by held-out year

## Structure

```
virtu_equity/
  schema.py              Market/UnifiedSector enums, FundamentalsRow, PositioningRow,
                          sector-mapping tables -- the cross-market contract everything else honors
  fx.py                  shared, clearly-caveated approximate USD/INR rates
  entity_mapping.py       curated ISIN -> ticker reconciliation (India, demo scale)
  loaders/
    base.py               abstract FundamentalsLoader / PositioningLoader + schema validation
    india_fundamentals.py REAL loader, parses NIFTY50_10Year_Dataset.xlsx -> 500-row panel
    india_institutional.py REAL loader, parses AMFI-style monthly disclosure -> positioning rows
    us_edgar.py            architected against edgartools/SEC EDGAR, network-gated (see below)
    europe_stoxx.py        architected against ETF-holdings-as-proxy + a fundamentals vendor,
                            network-gated; institutional positioning has NO implemented source
                            for Europe and returns an empty frame on purpose, not a fabricated one
  features/engineering.py  leakage-free trailing/cross-sectional features, forward-return target,
                            institutional snapshot + flow (flow correctly returns empty with <2 snapshots)
  validation/
    metrics.py             rank IC, quintile spread, IC time-series summary (mean, IR, hit rate)
    walk_forward.py        ANCHORED/ROLLING splitters + a hard assertion against lookahead
  models/
    baseline.py            Ridge
    gbm.py                 XGBoost, deliberately shallow/regularized
    scoring.py             walk-forward evaluation runner + 0-100 percentile score conversion
  pipeline.py               wires all of the above into one runnable end-to-end script
INTEGRATION_CONTRACT.md     Phase 6 -- open questions for wiring this into Prince Engine Layer 1
tests/                      16 tests, including a regression test for a real date-parsing bug
                            caught while building this (see below)
```

## A real bug this caught, worth knowing about

`pd.to_datetime("January 31,2025")` -- no space after the comma, which is
exactly how the AMFI template renders its "as on" date -- silently parses
to year **0001** instead of raising an error. It was caught only because
the pipeline was run against the actual uploaded file and the FX-converted
totals didn't match the fund's own filed subtotal. Fixed by parsing
month/day/year as explicit regex groups instead of trusting
`to_datetime`'s free-form leniency; `test_positioning_loader_date_parsed_correctly`
guards against it regressing.

## Why US and Europe loaders are code, not data

This sandbox's bash tool has network egress allow-listed to package
registries and GitHub only (pypi.org, npmjs.org, github.com, etc.) -- it
cannot reach `api.sec.gov`, `www.sec.gov`, an ETF sponsor's holdings file,
or any fundamentals vendor's API. `loaders/us_edgar.py` and
`loaders/europe_stoxx.py` implement the exact same `FundamentalsLoader` /
`PositioningLoader` interface as the India loaders, with the real
`edgartools` call shape written out as a documented reference
implementation, but calling `.load()` here raises a clear
`NetworkUnavailableError` rather than hanging or faking a result. Run
these locally; nothing about their internals should need to change to do
so, only the execution environment.

## Verified data, not just illustrative

`loaders/india_verified_snapshot.py` reads real consolidated financials for
**all 6 reconciled tickers** (SBIN, NTPC, POWERGRID, ONGC, COALINDIA, BPCL --
the full overlap with the AMFI fund's holdings) fetched from screener.in's
public pages via the `web_fetch` tool *in this conversation* -- not via the
bash sandbox, which can't reach screener.in. Cached at
`loaders/verified_snapshots/screener_in_cache.json`; the loader reads that
cache and fetches nothing itself.

Comparing all 6 against the illustrative workbook (`outputs/illustrative_vs_verified.png`,
`outputs/illustrative_vs_verified_comparison.csv`) confirms the source
workbook's own disclaimer at scale, not just for one or two names: mean
revenue overstatement across all 6 tickers and all 10 years is **~126%**,
ranging from ~100% (POWERGRID) to ~190% (ONGC) -- consistently in one
direction, not noise. SBIN's net loss in FY2017-2018 (NPA crisis years)
is also confirmed missing from the illustrative data.

**Market cap remains an open, documented gap.** Computing it needs a
historical year-end price series, which Screener's default view doesn't
surface. Alpha Vantage's free tier does cover NSE/BSE symbols and was the
planned next step, but two things block it specifically for me, not just
in principle: it requires a self-registered API key (a human has to sign
up), and even with a key, this sandbox has no path to call it -- the bash
network doesn't reach alphavantage.co, and `web_fetch` can only retrieve
URLs that already appeared in a search result, not an arbitrary
credentialed API call I construct myself. This is different from how
Screener.in worked (public, unauthenticated, indexed pages). Whoever picks
this up next should register a free Alpha Vantage key and either run the
fetch locally, or hand the key over for a properly architected loader.

## Honest read of the validation results

Ridge (mean IC ≈ 0.055, hit rate 4/6 years) modestly beats a naive
single-factor baseline (sector-relative PE alone, mean IC ≈ 0.021) and is
the more reliable candidate. GBM underperforms the naive baseline (mean
IC ≈ -0.075) -- the small sample (≤331 training rows per fold) and the
illustrative dataset's "stochastic smoothing" give a flexible tree
ensemble plenty of room to fit noise instead of signal, which is the same
overfitting failure mode that produced the original `NIFTY50_XGBoost_Model.xlsx`'s
misleadingly strong 0.92 LOO-CV R^2 -- just visible now via an honest
out-of-sample metric instead of hidden behind feature leakage. None of
these numbers should be read as a usable trading signal: they're a
methodology demonstration on illustrative data. The thing that should
carry forward to real data is the **pipeline**, not these specific scores.
