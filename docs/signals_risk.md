# Signals and risk (M10)

## Signal engine (`astra.signals`)

A signal is a research view (`BULLISH`, `BEARISH` or `NO_SIGNAL`), never an order.

1. **History known at the time.** Only out-of-sample forecasts whose outcome was known before the signal date
   (`label_end < date`) are used.
2. **Weights from evidence.** Source weights minimise out-of-sample log loss on that history, on the simplex.
   No weight is set by hand.
3. **Skill test.** The combined forecast must beat the base rate out of sample (per-date loss differences,
   Newey-West errors).
4. **Distribution.** Outcomes that followed past combined forecasts within ±0.05 of today's give empirical
   return quantiles (5/25/50/75/95%), a mean, and a Wilson interval for the hit rate.
5. **Agreement and uncertainty.** Weighted share of sources on the signal's side, and their dispersion.
6. **Regime.** When a regime label is given, skill must also be shown inside that regime.

`NO_SIGNAL` is returned, with every reason listed, when: history is too short; a source forecast is missing;
the combination does not beat the base rate; the edge is too small; sources disagree; too few comparable past
forecasts exist; the hit-rate interval includes 50%; the expected return does not cover round-trip costs; or
skill is not shown in the current regime. All thresholds live in `SignalPolicy`.

## Risk engine (`astra.risk`)

- **VaR and ES:** historical, parametric normal, Cornish-Fisher, and filtered historical simulation
  (GARCH(1,1) with Student-t residuals). Losses are positive numbers.
- **VaR backtests:** Kupiec proportion of failures and Christoffersen independence, plus a rolling
  one-day-ahead backtest helper.
- **Monte Carlo:** stationary block bootstrap of whole historical days (keeps correlations), or multivariate
  normal with Ledoit-Wolf covariance. Results carry `label = "simulated"`.
- **Stress tests:** replay of historical windows (2008, 2010, 2011, 2018 twice, 2020, 2022 by default) on today's
  positions using each asset's own return. Assets without data are proxied by beta times a benchmark only when
  betas are supplied, and are otherwise listed as missing, never counted as zero. Hypothetical shocks reprice
  options fully with BSM (spot, volatility and time shifts).
- **Exposure:** gross, net, long, short, largest position, top-5 share, HHI and effective number of positions;
  sector exposure (unclassified names kept); beta exposure; option greeks aggregated in dollars (delta, gamma per
  1% move, vega per volatility point, theta per day); limit checks.

## Verification

VaR and ES match the normal closed form; Cornish-Fisher reduces to normal without skew or kurtosis and is larger
with fat tails; FHS reacts to a volatility jump; Kupiec matches its formula; Christoffersen flags clustered
exceptions; Monte Carlo VaR matches the analytic value for independent normals; stress and greek numbers match
hand calculations. Signal tests cover every NO SIGNAL reason, weights that favour the informative source, and a
check that rewriting outcomes not yet known at the signal date changes nothing.
