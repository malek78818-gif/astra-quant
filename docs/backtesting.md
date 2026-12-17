# Equity backtesting (M7)

All results are hypothetical: simulated fills on historical data. `BacktestResult.hypothetical` is always true and
`data_source` names the snapshot (or the `synthetic:` label) the run used.

## Timeline of a session

1. **Before the open:** splits multiply share counts on the ex-date. Cash dividends are credited on the ex-date
   (shorts pay them).
2. **At the open:** target weights decided `delay` sessions earlier (default 1, after the previous close) are
   turned into whole-share orders against the equity marked at the open. Reductions run before additions.
   Each order is capped at `max_participation` of 20-day dollar volume (the rest is logged as a partial fill).
   A name with no bar (a halt) is not traded and an `unfilled_no_bar` event is logged. A name with fewer than
   5 sessions of volume history is not traded.
3. **At the close:** positions are marked; short borrow is charged daily. A name on its last session is closed
   at the close times `1 + delisting return`. If the vendor gave no delisting return the close is used and the
   result carries a warning.
4. **After the close:** on rebalance days the strategy gets a `HistoryView` holding data up to that session only.

## What strategies see

`HistoryView.adjusted_close()` returns total-return adjusted closes computed from splits and dividends with
ex-dates on or before the decision date (`close[s] * G[t] / G[s]` with a forward cumulative factor `G`). A split
that happens later cannot change what the strategy saw. `tradable()` excludes names without a bar and names on
their final session. Tests change prices after a date and check that every earlier decision is identical.

## Costs (`CostModel`)

Per order: commission (`commission_per_share`, `min_commission`), slippage in basis points
`half_spread_bps + impact_coef * daily_vol * sqrt(order / ADV) * 10^4` (square-root impact, daily volatility and
dollar ADV from the 20 sessions before the fill), an optional sale fee, and short borrow per year. Defaults
(0.5 cents a share with a $1 minimum, 5 bps half-spread, impact coefficient 1, 5% participation, 50 bps
borrow) are assumptions and are stored with every run.

## Metrics (`performance`)

Total return, CAGR, volatility, Sharpe, Sortino, max drawdown and its duration, Calmar, daily VaR and expected
shortfall at 95%, skew, kurtosis, best and worst day, share of positive days, probabilistic Sharpe ratio.
With trades: number of closing trades, win rate, average win and loss, profit factor, annual turnover and total
costs. With weights: average gross and net exposure. With a benchmark: beta, alpha, correlation, tracking error,
information ratio. A "trade" is one closing fill, and its P&L uses average cost net of that fill's costs.

## Robustness tools

- `walk_forward`: rolling train/test folds. Parameters are chosen by in-sample net Sharpe and run unchanged on the
  next test window. Only test windows form the reported record. The deflated Sharpe ratio uses the number of
  parameter sets and the variance of their in-sample Sharpes.
- `parameter_sensitivity`: metrics over a grid. Look for plateaus, not peaks.
- `cost_sensitivity`: costs at 0x, 1x, 2x and 3x.
- `delay_sensitivity`: fills 1, 2 and 5 sessions after the decision.

## Building data from the store

`market_data_from_store(store, start, end)` takes the universe listed at `start`, including names that delist
later, plus their unadjusted bars, corporate actions and delisting dates from a snapshot.
