# Options analytics (M6)

`astra.options` works on observed chains only (from `PointInTimeStore.option_chain` or a vendor batch). Every
interpolated or model value is labelled as derived; no quote is ever filled in.

## Pricing

- `bsm_price`, `bsm_greeks`: Black-Scholes-Merton with continuous dividend yield. Greeks per share: delta,
  gamma, vega (per 1.00 vol), theta (per year), rho (per 1.00 rate), vanna, vomma.
- `crr_price`, `crr_greeks`: Cox-Ross-Rubinstein tree for American exercise. Discrete cash dividends use the
  escrowed-dividend model (tree on S less PV of dividends; remaining dividends added back when testing early
  exercise), so early exercise of calls before an ex-date is captured.
- Time is ACT/365 from the quote time to 16:00 New York on the expiry date (daylight-saving aware).

## Implied volatility

`implied_vol` solves with Brent's method on [0.0001, 5]. A price below the zero-volatility value, above the
maximum-volatility value, or at the lower bound returns no volatility and a reason. American calls without
dividends use the exact BSM value (early exercise is never optimal).

## Chain analytics

`analyse_chain(chain, MarketInputs(rate, rate_source, dividend_yield, dividends, dividend_source))` adds:
time to expiry, mid, spread, relative spread, intrinsic value, log-moneyness, IV from mid, bid and ask, greeks,
flags (`zero_bid`, `crossed`, `low_bid`, `wide_spread`, `low_open_interest`, `ask_below_intrinsic`, `no_iv`)
and a `liquid` column. The rate and dividend sources are copied into every row.

`parity_table` checks put-call parity per strike against executable prices (buy at ask, sell at bid): the
European identity, the American bounds `S - PV(D) - K <= C - P <= S - K e^(-rT)`, and the implied forward.

## Surface

- `smile`: out-of-the-money IVs for one expiry.
- `atm_iv`: ATM IV per expiry, interpolated in log-moneyness between quoted strikes on either side of the money.
- `constant_maturity_iv`: linear interpolation in total variance between bracketing expiries; NaN outside.
- `delta_skew`: 25-delta put and call IV, risk reversal and butterfly.
- `expected_move`: ATM straddle mid and the one-standard-deviation move `S * IV * sqrt(t)`.
- `put_call_ratios`: volume and open interest (OI is as of the prior session).
- `iv_rank_percentile`: trailing window only.

## Options features

`astra.options.features.FEATURES` lists them: `atm_iv_30d`, `atm_iv_60d`, `iv_term_slope`, `skew_25d`,
`expected_move_pct`, `put_call_volume`, `put_call_open_interest`, `iv_rank_252`, `iv_percentile_252`,
`iv_minus_rv21`. Each is computed from one day's chain plus trailing history.

## Strategies

Constructors: `long_call`, `long_put`, `vertical`, `calendar`, `diagonal`, `iron_condor`, `covered_call`,
`cash_secured_put`, `straddle`, `strangle`. `price_strategy` fills buys at the ask and sells at the bid (mid
shown alongside) and refuses legs with no quote or failing liquidity rules unless `allow_illiquid=True`, which
adds a warning. `risk_profile` gives max profit and loss (inf when unbounded), breakevens, capital required and
an optional model probability of profit, labelled as a risk-neutral lognormal figure. Calendars and diagonals
need an explicit volatility for the later leg, which is a model value.

## Verification

- BSM against Hull's textbook example; parity to 1e-12; all greeks against finite differences.
- American puts against published accurate values (K=40, r=6%, vol=20%, T=1: 4.4867, 2.3196, 1.1135).
- Tree converges to BSM for European options and for American calls without dividends; escrowed European
  call equals BSM on the dividend-reduced spot; a large dividend creates an early-exercise premium.
- IV round trips, refusals for impossible prices, and IV recovery from a synthetic chain with a known smile.
- Parity holds on a consistent chain and a planted violation is caught.
