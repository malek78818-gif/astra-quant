# Astra Quant

An institutional-style **quantitative research and paper-trading laboratory** for US equities, ETFs and listed
options. It is strictly educational: there is no brokerage connectivity, no real-money execution and no
autonomous trading, and the test suite fails if a brokerage SDK or order-routing code is added.

> Status: **all 12 milestones built** (live vendor checks pending your subscriptions). See the
> [architecture and implementation plan](https://claude.ai/artifact/2aay4Zc29ZTreH7jSFG99n) and
> [`docs/milestones.md`](docs/milestones.md).

## Principles

1. Never fabricate financial data, and never present simulated data as real.
2. Never use information that was not available at the prediction timestamp.
3. Never claim profitability without out-of-sample, after-cost evidence.
4. Never ignore transaction costs or liquidity.
5. Never silently discard failed data checks: rows are flagged, issues are recorded, critical issues block use.
6. Never connect to a brokerage or execute real trades.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # unit tests (integration tests skip without a database)
ruff check . && mypy astra  # lint and types

# PostgreSQL (integration tests and the point-in-time store)
docker compose up -d db
export ASTRA_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra
export ASTRA_TEST_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra_test
astra db upgrade
pytest tests/integration
```

Ingest, freeze a snapshot and open the dashboard (full walkthrough in [`docs/setup.md`](docs/setup.md)):

```bash
astra ingest equities --symbols SPY,AAPL --start 2015-01-01 --end 2025-12-31 --dry-run
astra ingest equities --symbols SPY,AAPL --start 2015-01-01 --end 2025-12-31
astra snapshot create --description "research set 1"
astra dashboard            # Streamlit, http://localhost:8501
```

Run the data-quality engine on a CSV export:

```bash
astra dq path/to/AAPL_daily.csv --dataset daily_bars --actions path/to/AAPL_actions.csv --issues-out issues.csv
# exit code 0 = no critical issues, 2 = critical issues found
```

Expected CSV columns are listed in [`docs/data_quality.md`](docs/data_quality.md).

## Configuration

Settings live in `config/default.yaml` (override the path with `ASTRA_CONFIG`). Secrets are never stored in
config files: API keys come from `ASTRA_<PROVIDER>_API_KEY` environment variables, the database URL from
`ASTRA_DATABASE_URL`, and the loader rejects any file that contains an inline key.

## Layout

```
astra/
  config/      typed settings (pydantic) and YAML loading
  core/        types, errors, NYSE calendar, hashing, structured logging
  data/
    providers/ provider protocol, RawBatch, HTTP client, Sharadar, ThetaData, CSV file provider, registry
    reference.py listing/delisting dates and classifications from vendor reference data
    quality/   data-quality checks and engine
    corporate_actions.py  split/dividend adjustment factors
    ingest.py  lineage-preserving ingestion into PostgreSQL
    snapshot.py frozen data snapshots and DQ overrides
    pit_store.py point-in-time reads (bars, actions, fundamentals, option chains, universe)
  db/          SQLAlchemy models and sessions
  features/    feature catalog
  research/    statistical studies (ResearchResult)
  options/     pricing, implied volatility, surface, strategies
  backtest/    equity and chain-based options backtesting, walk-forward
  ml/          purged walk-forward ML, calibration, model registry
  signals/     BULLISH / BEARISH / NO SIGNAL engine
  risk/        VaR, Monte Carlo, stress tests, exposures and limits
  paper/       hypothetical paper-trading ledger
  dashboard/   Streamlit + Plotly app (11 pages)
  cli.py       `astra` command
tests/unit/    unit tests
tests/integration/ PostgreSQL tests (ingestion, snapshots, look-ahead and leakage properties)
migrations/    Alembic migrations (synthetic fixtures with planted defects; never used as market data)
docs/          methodology, limitations, milestones
```

## Documentation

- [Setup and installation](docs/setup.md) · [Architecture](docs/architecture.md) ·
  [Testing](docs/testing.md) · [Methodology index](docs/methodology.md) · [Dashboard](docs/dashboard.md)

- [Data quality](docs/data_quality.md): every rule, its severity and how it is computed.
- [Point-in-time storage](docs/point_in_time.md): availability times, snapshots, adjustment convention.
- [Data providers](docs/providers.md): Sharadar and ThetaData setup and conversion rules.
- [Features](docs/features.md): catalog, formulas and point-in-time tests.
- [Statistical research](docs/research.md): every study, its method, and the reference it is checked against.
- [Options analytics](docs/options.md): pricing, implied volatility, surface, features and strategies.
- [Backtesting](docs/backtesting.md): timeline, costs, metrics, walk-forward and sensitivity tools.
- [Machine learning](docs/ml.md): targets, purged walk-forward validation, calibration and the model registry.
- [Signals and risk](docs/signals_risk.md): NO SIGNAL policy, VaR, stress tests and exposures.
- [Paper trading](docs/paper_trading.md): hypothetical ledger, daily cycle and CLI.
- [Known limitations](docs/limitations.md): updated at every milestone.
- [Milestones](docs/milestones.md): plan and status.
