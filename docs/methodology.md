# Methodology index

| Topic | Document |
| --- | --- |
| Data-quality rules and severities | [data_quality.md](data_quality.md) |
| Point-in-time storage, snapshots, adjustment convention | [point_in_time.md](point_in_time.md) |
| Vendor conversion rules | [providers.md](providers.md) |
| Feature formulas | [features.md](features.md) |
| Statistical studies and their references | [research.md](research.md) |
| Option pricing, IV, surface, strategies | [options.md](options.md) |
| Backtest timeline, costs, metrics, walk-forward | [backtesting.md](backtesting.md) |
| ML targets, validation, calibration, registry | [ml.md](ml.md) |
| Signal policy, VaR, stress, exposures | [signals_risk.md](signals_risk.md) |
| Paper-trading cycle | [paper_trading.md](paper_trading.md) |
| Known limitations | [limitations.md](limitations.md) |

## How to read a result

Every study, backtest and model report states its data source, sample, assumptions, estimates with
uncertainty, diagnostics and limitations. A result is evidence only if it is out of sample, after costs,
corrected for the number of things tried, and stable across parameters and periods. The platform reports when
these conditions fail and defaults to NO SIGNAL when the evidence is thin.
