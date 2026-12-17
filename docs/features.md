# Feature engine

Features are pure functions of one security's history up to and including each session
(`astra/features/`). Every feature declares its lookback (sessions before the first valid value, earlier values
are NaN and never filled) and its lag (extra sessions before the value may be used).

## Point-in-time guarantees

* **No future data:** a test perturbs every price, volume and benchmark value after a cut-off date and
  checks that no feature value at or before the cut-off changes.
* **Scale invariance:** every technical and statistical feature is a ratio, return or oscillator, never a price
  level. Back-adjusted prices are rescaled whenever a new split or dividend becomes known, and a scale-invariant
  feature is unchanged by that rescaling. A test multiplies all prices by a constant and checks that nothing
  changes.
* **Fundamentals** are joined with `merge_asof` on the filing's `available_at` against each session's 16:00
  New York close, so a filing made after the close is first used the next session.

## Verification

RSI, ATR, ADX, EMA, MACD and Bollinger %B are checked against independent loop implementations of Wilder's
and the standard formulas. Skewness and kurtosis are checked against `scipy.stats` (bias-corrected), beta
against `numpy.polyfit`, and autocorrelation against `numpy.corrcoef`.

## Catalog

| Feature | Kind | Definition | Lookback | Lag |
| --- | --- | --- | --- | --- |
| `ret_1d` | statistical | 1-session simple return | 2 | 0 |
| `ret_5d` | statistical | 5-session simple return | 6 | 0 |
| `ret_21d` | statistical | 21-session simple return | 22 | 0 |
| `ret_63d` | statistical | 63-session simple return | 64 | 0 |
| `zscore_20` | statistical | (close - mean20) / sd20 | 20 | 0 |
| `rvol_21` | statistical | annualised 21-session realised volatility | 22 | 0 |
| `rvol_63` | statistical | annualised 63-session realised volatility | 64 | 0 |
| `vol_ratio_21_126` | statistical | 21-session vol / 126-session vol | 127 | 0 |
| `skew_63` | statistical | 63-session skewness of log returns | 64 | 0 |
| `kurt_63` | statistical | 63-session excess kurtosis of log returns | 64 | 0 |
| `autocorr_63` | statistical | 63-session lag-1 autocorrelation of log returns | 65 | 0 |
| `bench_corr_63` | statistical | 63-session correlation with benchmark | 64 | 0 |
| `beta_126` | statistical | 126-session beta to benchmark | 127 | 0 |
| `drawdown_252` | statistical | close / trailing 252-session high - 1 | 1 | 0 |
| `sma_ratio_20` | technical | close / SMA20 - 1 | 20 | 0 |
| `sma_ratio_50` | technical | close / SMA50 - 1 | 50 | 0 |
| `sma_ratio_200` | technical | close / SMA200 - 1 | 200 | 0 |
| `ema_ratio_12` | technical | close / EMA12 - 1 | 12 | 0 |
| `ema_ratio_26` | technical | close / EMA26 - 1 | 26 | 0 |
| `rsi_14` | technical | Wilder RSI(14) | 15 | 0 |
| `atr_pct_14` | technical | ATR(14)/close | 15 | 0 |
| `adx_14` | technical | Wilder ADX(14) | 28 | 0 |
| `macd_line` | technical | (EMA12-EMA26)/close | 26 | 0 |
| `macd_hist` | technical | MACD histogram / close | 34 | 0 |
| `bb_pctb_20` | technical | Bollinger %B (20, 2sd) | 20 | 0 |
| `bb_width_20` | technical | Bollinger bandwidth (20, 2sd) | 20 | 0 |
| `volume_trend_5_50` | technical | 5-session / 50-session average volume | 50 | 0 |
| `mom_12_1` | technical | Return from t-252 to t-21 | 253 | 0 |
| `mom_3m` | technical | 63-session return | 64 | 0 |
| `rel_strength_63` | technical | 63-session return minus benchmark's | 64 | 0 |

Fundamental features (`astra/features/fundamental.py`): `rev_growth_yoy`, `eps_growth_yoy` (TTM vs the period
ending 330 to 400 days earlier), `gross_margin`, `op_margin`, `net_margin`, `fcf_margin` (TTM),
`debt_to_equity`, `cash_to_assets` (latest quarter), `pe_ttm`, `ps_ttm`, `pb`, `fcf_yield` (unadjusted close x
basic shares). Ratios with a non-positive denominator are left empty.

Options features (IV percentile, skew, term structure, put/call ratios, greeks) are built with the options
analytics in milestone 6.
