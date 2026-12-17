# Data-quality engine

The engine (`astra.data.quality.QualityEngine`) runs a set of checks over a dataset and returns a `DQReport`.
It **never drops, edits or fills** rows. It adds a `quality_flags` bit mask column (see
`astra.core.types.QualityFlag`) and a list of `DQIssue` records. `DQReport.assert_usable()` raises
`DataQualityError` while critical issues are open, unless an explicit `Override(reason, approved_by, rules)`
is supplied; overrides are logged and kept on the report.

## Input contracts

| Dataset | Required columns | Optional |
| --- | --- | --- |
| `daily_bars` | symbol, session_date, open, high, low, close, volume | adj_close, vwap |
| `corporate_actions` | symbol, action_type (`split`, `reverse_split`, `dividend`, `special_dividend`), ex_date | ratio (new shares per old), amount (cash per share) |
| `option_quotes` | contract, underlying, quote_time, right, strike, expiry, bid, ask, underlying_price | bid_size, ask_size, volume, open_interest |

Unparseable dates or non-numeric values raise `DataIntegrityError` at load time; they are not coerced to empty.

## Daily-bar rules

| Rule | Severity | Definition |
| --- | --- | --- |
| duplicate_timestamp | critical | More than one row for (symbol, session_date); reports whether the duplicates agree |
| missing_value | critical | Empty OHLCV field (left empty) |
| non_session_date | warning | Bar dated on a day that is not an NYSE session |
| missing_sessions | warning, critical above 5% | NYSE sessions between a symbol's first and last bar with no row; the bar before each gap is flagged |
| ohlc_inconsistent | critical | high below max(open, close, low) or low above min(open, close, high) |
| non_positive_value | critical | Any price at or below zero, or negative volume |
| stale_price | warning | At least `stale_run_length` (default 5) consecutive bars with identical OHLC |
| abnormal_return | warning | Daily log return with robust z-score (median/MAD x 1.4826) above 10 **and** absolute size above 0.25 |
| unexplained_split_like_move | critical | An abnormal move whose price ratio is within 3% of a common split ratio, with no split recorded |
| adjustment_inconsistent | critical | The factor `adj_close / close` changes where no action is recorded, or by the wrong amount on an ex-date |

Adjustment reconciliation assumes backward adjustment. Across an ex-date the factor step must equal the split ratio
(splits) or `prev_close / (prev_close - dividend)` (cash dividends, CRSP convention, 0.5% tolerance because vendor
conventions differ); elsewhere it must be 1 within `adjustment_tolerance` (default 1e-4).

## Option-quote rules

| Rule | Severity | Definition |
| --- | --- | --- |
| duplicate_timestamp | critical | More than one quote for (contract, quote_time) |
| missing_quote_field | critical | Empty bid, ask or underlying price |
| negative_quote / crossed_quote | critical | bid or ask below zero; bid above ask |
| quote_after_expiry | critical | Quote dated after the expiry date |
| invalid_right | critical | Right not call/put |
| zero_bid | info | Bid of zero: there is no executable sell price |
| wide_spread | warning | (ask - bid) / mid above `max_relative_spread` (default 50%) |
| ask_below_intrinsic | warning | Ask more than $0.01 below intrinsic value at the recorded underlying price |
| stale_quote | warning | Bid and ask unchanged for `stale_run_length` snapshots while the underlying moved more than 1% |

## Batch-level rules

| Rule | Severity | Definition |
| --- | --- | --- |
| requested_data_missing | warning | The provider had nothing for some requested symbols or dates (nothing is substituted) |
| non_pit_source | info | The source has no availability timestamps; every row also gets the `NON_PIT_SOURCE` flag |
| empty_dataset | warning | Nothing to check |
