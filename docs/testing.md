# Testing

```bash
ruff check .
mypy astra                                   # strict
alembic upgrade head && alembic check        # migrations match the models
pytest                                       # unit tests; integration tests skip without a database
ASTRA_TEST_DATABASE_URL=... pytest           # full suite (240 tests, about 2 minutes, 91% coverage)
```

CI (`.github/workflows/ci.yml`) runs all of the above on Python 3.11 against PostgreSQL 16.

## What the tests cover

- **Look-ahead and leakage.** Reads after a snapshot cutoff raise; features computed on truncated history equal
  those on full history; ML folds are purged and embargoed; backtests fill only at the next session.
- **Calculation checks against independent references.** Examples: BSM against put-call parity and closed-form
  greeks; CRR against BSM for European options; variance ratio and GARCH against `arch`; regressions against
  `statsmodels`; deflated Sharpe against the published formula; Kupiec and Christoffersen against hand
  calculations; corporate-action adjustment against CRSP-style factors.
- **Data quality.** Synthetic fixtures with planted defects; each rule must catch its defect.
- **Guardrails.** No brokerage SDK in dependencies; `paper_only` cannot be disabled; inline secrets rejected;
  ledger rows must be hypothetical.
- **Dashboard.** Every page renders against a fixture database with Streamlit's `AppTest`, and the research and
  backtest pages run their computation.

All fixture data is synthetic and labelled `synthetic test fixture`; it is never presented as market data.
