# Astra Quant

An institutional-style **quantitative research and paper-trading laboratory** for US equities, ETFs and listed
options. It is strictly educational: there is no brokerage connectivity, no real-money execution and no
autonomous trading, and the test suite fails if a brokerage SDK or order-routing code is added.

> Status: **Milestone 1 of 12** (foundations and data-quality engine). See the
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
pytest                      # unit tests
ruff check . && mypy astra  # lint and types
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
    providers/ provider protocol, lineage-stamped RawBatch, CSV file provider, registry
    quality/   data-quality checks and engine
  cli.py       `astra` command
tests/unit/    unit tests (synthetic fixtures with planted defects; never used as market data)
docs/          methodology, limitations, milestones
```

## Documentation

- [Data quality](docs/data_quality.md): every rule, its severity and how it is computed.
- [Known limitations](docs/limitations.md): updated at every milestone.
- [Milestones](docs/milestones.md): plan and status.
