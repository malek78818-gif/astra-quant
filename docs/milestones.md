# Milestones

| # | Milestone | Status |
| --- | --- | --- |
| M1 | Foundations and data-quality engine | Done (PR #1) |
| M2 | PostgreSQL schema, lineage, snapshots, point-in-time store, corporate-action adjustment | Done (PR #2) |
| M3 | Real provider adapters (equities, fundamentals, one options vendor) | Done offline (PR #3); live check needs your keys |
| M4 | Feature engine (technical, statistical, fundamental) with leakage tests | Done (PR #4) |
| M5 | Statistical research modules | Done (PR #5) |
| M6 | Options analytics (pricing, IV, greeks, surface) | Done (PR #6) |
| M7 | Equity backtesting engine | Done (PR #7) |
| M8 | Chain-based options backtesting | Done (PR #8) |
| M9 | Machine-learning engine | Done (PR #9) |
| M10 | Signals and portfolio risk | Done (PR #10) |
| M11 | Paper trading | Done (PR #11) |
| M12 | Streamlit dashboard and full documentation | Done (PR #12) |

Each milestone ends with: automated tests passing, an inspection of the implementation, calculation checks
against independent references, and an update to `docs/limitations.md`.
