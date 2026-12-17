# Architecture

```
 vendors (Sharadar, ThetaData, CSV)          astra/data/providers
        │  RawBatch: payload + request + retrieved_at + vendor label
        ▼
 data-quality engine                          astra/data/quality      issues flagged, never dropped
        │  critical issues block the batch unless an override is recorded
        ▼
 ingestion (lineage)                          astra/data/ingest.py    raw payload hash → normalised rows
        │  append-only rows keyed on available_at
        ▼
 PostgreSQL  ref / raw / md / dq / meta / sim astra/db
        │
        ▼
 snapshot (frozen batches + cutoff + hash)    astra/data/snapshot.py
        │
        ▼
 PointInTimeStore(session, snapshot_id)       astra/data/pit_store.py any read after the cutoff raises LookAheadError
        │
        ├── features            astra/features     technical, statistical, fundamental (as-reported, lagged)
        ├── research            astra/research     regressions, momentum, mean reversion, cointegration,
        │                                          factors, Bayesian, GARCH, regimes, multiple testing
        ├── options analytics   astra/options      BSM/CRR pricing, IV, greeks, surface, strategies
        ├── backtests           astra/backtest     equity engine, chain-based options engine, walk-forward
        ├── ML                  astra/ml           purged walk-forward, calibration, model registry
        ├── signals             astra/signals      BULLISH / BEARISH / NO SIGNAL with reasons
        ├── risk                astra/risk         VaR + backtests, Monte Carlo, stress, exposures, limits
        ├── paper trading       astra/paper        hypothetical ledger in schema sim
        └── dashboard           astra/dashboard    Streamlit + Plotly, 11 pages
```

## Design rules enforced in code

| Rule | Where it is enforced |
| --- | --- |
| No look-ahead | `PointInTimeStore._check`; feature and ML leakage tests; backtests fill at the next session |
| No silent data loss | DQ issues persisted in `dq.issue`; snapshots refuse open critical issues |
| No fabricated data | Every result carries `data_source`; synthetic inputs are labelled and warned |
| Costs and liquidity | `CostModel`, `OptionCosts`; options fill at bid/ask, missing quotes raise |
| No brokerage | No broker SDK dependency; a test fails if one is added; `paper_only` cannot be disabled; ledger rows carry a `hypothetical` check constraint |
| No profit claims | Backtest and ML results are labelled hypothetical; deflated Sharpe and multiple-testing corrections |

## Module map

| Package | Purpose | Document |
| --- | --- | --- |
| `astra/config` | Typed settings, inline-secret rejection | [setup.md](setup.md) |
| `astra/core` | Types, errors, NYSE calendar, hashing, structured logging (structlog) | |
| `astra/data` | Providers, DQ, ingestion, snapshots, PIT store, corporate actions | [data_quality.md](data_quality.md), [point_in_time.md](point_in_time.md), [providers.md](providers.md) |
| `astra/features` | Feature catalog | [features.md](features.md) |
| `astra/research` | Statistical studies returning `ResearchResult` | [research.md](research.md) |
| `astra/options` | Pricing and chain analytics | [options.md](options.md) |
| `astra/backtest` | Equity and options backtesting | [backtesting.md](backtesting.md) |
| `astra/ml` | Machine-learning engine | [ml.md](ml.md) |
| `astra/signals`, `astra/risk` | Signals and risk | [signals_risk.md](signals_risk.md) |
| `astra/paper` | Paper trading | [paper_trading.md](paper_trading.md) |
| `astra/dashboard` | Streamlit app | [dashboard.md](dashboard.md) |

## Reproducibility

A result is reproducible from (snapshot id, code version, parameters). Snapshots store a content hash of their
batches; the model registry stores the git commit, snapshot id, parameters and a SHA-256 of the artifact, and
refuses to load an artifact whose hash changed.
