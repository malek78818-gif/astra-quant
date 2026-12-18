# Dashboard

```bash
export ASTRA_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra
astra dashboard            # http://localhost:8501
```

Pick a snapshot in the sidebar; every page reads through the point-in-time store for that snapshot, so nothing
after its cutoff can appear. Each chart and table shows its data source label. Computations run only when you
press the page's button.

| Page | Shows |
| --- | --- |
| Overview | Snapshots, batches, open critical DQ issues, models, paper accounts, universe size |
| Data quality | Batches and whether they are blocked, issues by rule, issue table filtered by severity |
| Market data | Adjusted and raw prices, volume, corporate actions |
| Features | Feature values for a symbol from the catalog |
| Research | Runs a chosen study and shows estimates, diagnostics, limitations and warnings |
| Options | Chain analytics for an ingested date: ATM term structure, smiles, expected move, parity check, greeks |
| Backtest | Example equity strategies with costs; equity curve, drawdown, metrics, cost sensitivity |
| Options backtest | Put credit spread and iron condor on stored chains |
| ML | Purged walk-forward evaluation against baselines, calibration |
| Signals and risk | Signals with reasons (often NO SIGNAL), simulated VaR and ES, historical stress, limit checks |
| Paper | Hypothetical accounts, orders, fills and equity curves |

Every backtest, ML and paper page carries a "hypothetical" banner. Strategies offered are examples, not
recommendations.
