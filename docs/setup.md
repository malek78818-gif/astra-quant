# Setup and installation

## Requirements

- Python 3.11 or newer (CI runs 3.11; development used 3.13).
- PostgreSQL 16 (Docker Compose file included).
- For real data: your own Sharadar subscription (Nasdaq Data Link) and, for option chains, a ThetaData
  subscription with Theta Terminal v3 running on your machine. See [providers.md](providers.md).

## Install

```bash
git clone <your repo url> astra-quant && cd astra-quant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Database

```bash
docker compose up -d db        # creates databases astra and astra_test
export ASTRA_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra
export ASTRA_TEST_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra_test
astra db upgrade               # applies Alembic migrations 0001-0003
```

Schemas: `ref` (securities, listings, classifications), `raw` (vendor payloads), `md` (bars, actions,
fundamentals, option quotes), `dq` (issues, overrides), `meta` (batches, snapshots, model registry) and `sim`
(paper-trading ledger, every row labelled hypothetical).

## Secrets

API keys are read only from environment variables named `ASTRA_<PROVIDER>_API_KEY`, for example
`ASTRA_SHARADAR_API_KEY`. The config loader refuses a YAML file that contains a key, token or password. Do not
commit `.env` files; `.gitignore` excludes them.

## End-to-end workflow

```bash
# 1. Ingest (dry run first: fetches and runs data-quality checks, writes nothing)
astra ingest equities --symbols SPY,AAPL,MSFT --start 2015-01-01 --end 2025-12-31 --dry-run
astra ingest equities --symbols SPY,AAPL,MSFT --start 2015-01-01 --end 2025-12-31
astra ingest options --underlying SPY --on 2024-06-03 --max-dte 60     # needs Theta Terminal

# 2. Freeze a snapshot (refused while any batch has open critical DQ issues)
astra snapshot create --description "research set 1"
astra snapshot list

# 3. Explore
astra dashboard                  # or: streamlit run astra/dashboard/app.py

# 4. Paper trading (hypothetical only)
astra paper open demo --cash 100000
astra paper order <account_id> SPY 10 --decided 2025-06-02
astra paper process <account_id> --date 2025-06-03 --snapshot <snapshot_id>
astra paper status <account_id>
```

Research, backtests and ML are also plain Python APIs; each module's document shows example calls.

## Configuration

`config/default.yaml` holds non-secret settings: provider switches and rate limits, data-quality thresholds,
calendar (XNYS) and log level. Pass another file with `--config` or `ASTRA_CONFIG`. `paper_only` cannot be set
to false; the settings model rejects it.
