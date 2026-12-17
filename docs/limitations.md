# Known limitations

Updated at the end of every milestone.

## Milestone 12 (dashboard and documentation)

- **Local, single-user app.** The dashboard has no authentication; run it on your own machine only.
- **Computations run in the request.** Long backtests and ML runs block the page; there is no job queue, and
  results are not cached between sessions (registered models are).
- **Pages show what has been ingested.** With the sample-tier Sharadar key and no ThetaData terminal, most pages
  will show "no data" messages rather than charts; nothing is filled in.
- **Dashboard tests** check that every page renders and that the research and backtest buttons run against a
  synthetic fixture database. They do not check chart appearance.
- **Live vendor runs are untested here.** Sharadar was checked read-only with a sample-tier key; ThetaData needs
  Theta Terminal on your machine.

## Milestone 11 (paper trading)

- **Daily cycle only.** Orders are market-on-open; there are no limit, stop or intraday orders.
- **Options are not paper-traded yet.** The ledger handles equities and ETFs; option strategies can be studied
  in the M8 chain backtester.
- **Prices depend on ingestion.** Paper fills use whatever has been ingested and snapshotted. With the
  sample-tier Sharadar key no current prices exist, so live paper trading needs a paid data plan.
- **Delistings** are not processed automatically in the ledger; a delisted holding shows as stale until it is
  closed with an order.
- **Same cost model as backtests.** Its defaults are assumptions, not measured execution quality.

## Milestone 10 (signals and risk)

- **Signals need out-of-sample history.** Until M9 walk-forward predictions have accumulated (250 dates by
  default), every signal is NO SIGNAL. That is intended.
- **Comparable-forecast buckets reuse the history the weights were fitted on**, so the reported distribution is
  slightly optimistic. Weights are refitted at each date using only outcomes known by then.
- **Base rate for the skill test** is the full-history event rate, which is known only in hindsight; this makes
  the test slightly harder to pass, not easier.
- **Historical stress windows** need prices for those dates in the store; with the sample-tier Sharadar key
  they are empty and reported as missing.
- **Parametric and Monte Carlo VaR** assume constant weights over the horizon and no intra-horizon trading.
- **Option stress uses BSM** (European, no dividends) for speed; American early exercise is ignored in shocks.
- **Sector data** comes from `ref.classification`, which is filled only when a vendor supplies it (Sharadar
  TICKERS does). Names without a sector appear as "Unclassified".

## Milestone 9 (machine-learning engine)

- **Calibrated classifiers are fitted on 80% of each training window**; the rest calibrates them. A model refit
  on all data would be slightly stronger but its calibration could not be checked.
- **Small hyperparameter grids.** Tuning is deliberately limited to reduce overfitting; it is not exhaustive.
- **The loss-difference test** assumes the per-date differences are stationary; with few test dates its p-values
  are rough. Multiple models and targets need a multiple-testing correction (M5's `benjamini_hochberg`).
- **Cross-sectional dependence.** Rows on the same date are correlated; tests aggregate per date first, but
  permutation importance does not.
- **Artifacts are joblib pickles.** Load only artifacts you created; the hash check catches changes after
  registration, not a malicious file registered in the first place.
- **No live model yet.** Tests use synthetic panels with planted signal (detected) and with no signal (reported
  as no edge). Nothing has been trained on market data.

## Milestone 8 (options backtesting)

- **End-of-day quotes only.** Fills use the next session's closing NBBO, so intraday entries and exits, and the
  size available at the quote, are not modelled. Quoted size is not enforced.
- **Assignment is a rule, not a forecast.** Early assignment follows the dividend and low-extrinsic rules above.
  Real assignment is random and can happen earlier or not at all.
- **Pin risk and after-hours moves** at expiry are ignored: settlement uses the official close.
- **Margin is not modelled.** Equity can fall below broker maintenance requirements without a margin call.
- **Splits close positions** rather than adjusting contracts; special dividends that trigger OCC adjustments are
  treated as ordinary dividends.
- **Strike selection uses European deltas** from the mid, an approximation for American equity options.
- **Stock legs** (covered calls) are not supported in chain backtests yet; covered-call analytics exist in M6.
- **Tests use synthetic chains** generated with BSM. No ThetaData history has been replayed yet; that needs
  the Theta Terminal running on your machine.

## Milestone 7 (equity backtester)

- **Daily bars only.** Fills are at the open plus modelled slippage; intraday paths, auctions and queue position
  are not simulated. Stop orders and limit orders are not supported.
- **Cost defaults are assumptions.** The half-spread and impact coefficient are not calibrated to quotes.
  Use `cost_sensitivity` before trusting any result.
- **Dividends are credited on the ex-date**, not the pay date, and withholding tax is ignored.
- **Delisting returns.** Sharadar's delisting returns are not ingested yet, so delisted positions close at the
  last price with a warning. That flatters strategies that hold failing companies.
- **Unsupported corporate actions** (spin-offs, mergers paid in stock, rights) are not modelled; a position
  through one will show a price jump.
- **Shorting** assumes borrow is always available at a flat rate; recalls and hard-to-borrow fees are ignored.
- **Cash earns nothing** and margin interest is not charged on negative cash.
- **Universe membership** comes from listing dates; index membership history is not available, so
  index-constrained strategies need their own point-in-time constituent lists.
- **Example strategies** (`BuyAndHold`, `CrossSectionalMomentum`, `MovingAverageTrend`) exist to test the engine
  and make no claim of profitability. Tests use synthetic bars.

## Milestone 6 (options analytics)

- **Risk-free rate and dividends are inputs.** No rate provider is connected yet, so the caller supplies the
  rate with its source and the source is stored with every analysed row. Dividends should be announced ones
  from the point-in-time store; a yield assumption must be labelled as such.
- **American pricing is slow in pure Python.** A 150-step tree for IV and greeks takes about 40 ms per contract
  (around 10 s for 250 contracts). Large chains should set `spread_ivs=False` or filter strikes first.
- **Escrowed-dividend model.** It slightly misprices options when dividends are large relative to the price;
  borrow costs and hard-to-borrow fees are not modelled.
- **End-of-day quotes.** ThetaData EOD quotes and the underlying close are not simultaneous, so small parity
  and IV errors are expected near the close. OI is as of the prior session.
- **No extrapolation.** Constant-maturity IV and ATM IV are NaN when the target is outside quoted expiries or
  strikes. That is deliberate.
- **Probability of profit is a model figure** (risk-neutral lognormal), not a forecast.
- **Capital required is simplified.** Defined-risk spreads use max loss; cash-secured puts the strike cash;
  covered calls the net debit. Broker margin rules differ.
- **Tests use synthetic chains** generated from known models; live ThetaData checks wait on Theta Terminal.

## Milestone 5 (statistical research engine)

- **Research statistics are gross of costs.** Momentum and pairs studies measure predictability, not tradable
  profit. Net results come from the M7 backtester.
- **Normal and linear assumptions.** Bayesian intervals assume normal returns, so fat tails make them too
  narrow. Regressions assume linear conditional means.
- **Overlapping targets.** `ols` defaults to the Newey-West lag rule; overlapping forward returns need at least
  `horizon - 1` lags passed explicitly. `logit` uses HC1 errors and does not correct for overlap.
- **Delisting returns.** Cross-sectional momentum closes a delisted name at its last price. Vendor delisting
  returns are not applied, so results for names that delist for cause are optimistic.
- **Johansen with driftless prices.** With an unrestricted constant the trace test over-rejects the full-rank
  hypothesis in finite samples (about 1 in 6 planted single-relationship pairs in tests). A full-rank answer
  should be treated with suspicion; `det_order=-1` is available.
- **Local optima.** Markov-switching likelihoods have several optima. The fit uses 20 seeded random starts and is
  reproducible, but a different seed can give a different answer on real data.
- **Multiple testing is not automatic.** Studies report raw p-values. Running many (pairs, characteristics,
  lookbacks) requires passing them through `benjamini_hochberg` or `holm`.
- **Tests use synthetic series with planted effects.** They verify the estimators and timing rules, not that any
  effect exists in real markets.

## Milestone 4 (feature engine)

- **Options features move to M6**, where implied volatility and greeks are computed.
- **Valuation multiples use reported basic shares** from the latest quarterly filing. A split after that
  filing distorts market cap until the next filing; a split adjustment for shares is a follow-up.
- **TTM values rely on the ART dimension.** Companies without as-reported trailing values get no TTM features.
- **Feature cache** is keyed by a hash of the input panel and feature definitions; it is local Parquet, not yet
  registered in the database.
- **Synthetic test series.** Feature tests run on random-walk fixtures; they verify formulas and timing, not that
  any feature predicts anything.

## Milestone 3 (Sharadar and ThetaData adapters)

- **Live checks so far (2026-12-17).** A Sharadar dry run on a sample-tier key confirmed the SEP, ACTIONS
  and TICKERS formats. AAPL Sep–Dec 2018 bars were un-split correctly (close 228.36 on 2018-09-04) and passed
  every data-quality check, including dividend reconciliation against Sharadar's `closeadj`. Dividends converted
  to as-paid amounts match AAPL's history ($0.73 in 2018 and $0.205 after the 2020 4:1 split). SF1 and SFP
  returned no rows on that key, so fundamentals and ETF prices are still untested live. ThetaData has not been
  run live.
- **Unsplit OHLV is derived.** Sharadar publishes split-adjusted open/high/low/volume; Astra recovers unadjusted
  values with the split factor. Close is observed directly (`closeunadj`).
- **SF1 filing time of day** is unknown; 23:59 New York on the filing date is used.
- **Sector and industry** from TICKERS are current values only. Point-in-time sector exposure before the
  retrieval date is unavailable until a historical classification source is added.
- **Ticker changes** are handled through Sharadar's permaticker, but `ACTIONS` ticker-change events are not yet
  replayed into `ref.symbol_history`; a renamed company's old ticker resolves only through bars ingested under it.
- **Spin-offs** are recorded and reported (warning), not adjusted for.
- **ThetaData quote/underlying timing.** Option bid/ask are from report generation (~17:15 New York) while the
  underlying price is the 16:00 close; the intrinsic-value check is a warning for that reason.
- **Greeks and IV from ThetaData are not ingested**; Astra computes its own in M6 so models are consistent.
- **Bulk history.** Ingesting many years of full chains row-by-row into PostgreSQL will be slow; Parquet
  partitions for bulk chains arrive with options backtesting (M8).

## Milestone 2 (database and point-in-time store)

- **Inferred availability.** Vendors rarely publish when an end-of-day bar became available, so bars use
  16:00 New York + 2 h unless the source supplies a time. Rows carry `available_at_inferred = true`.
- **Corporate-action availability** defaults to the ex-date when no declaration date is supplied, which is
  later than reality (usually announced earlier) and therefore safe for look-ahead but can make a split look
  unannounced on the days before it. Sharadar supplies declaration dates for dividends; splits may stay inferred.
- **Symbol changes.** Securities are matched by ticker via `ref.symbol_history`. Ticker changes and reused
  tickers need permanent vendor ids, which arrive with the Sharadar adapter in M3; until then a reused ticker
  maps to the same security.
- **Bars are checked without stored corporate actions** unless the caller passes them to `IngestService.ingest`,
  so the adjustment reconciliation runs only when both are supplied together.
- **Unsupported actions** (spin-offs, rights, mergers) are listed in `adjustment_problems` and not applied.
- **Option quotes are stored row-wise in PostgreSQL.** Full historical chains (tens of millions of rows) will move
  to Parquet partitions referenced from `market.dataset_ref` in M3/M8.
- **Delisting dates** are set on `ref.security`; populating them automatically comes with the M3 vendor adapter.

## Milestone 1 (foundations and data quality)

- (Resolved in M2: issues and lineage are now persisted in `ops.dq_issue` and `ops.ingest_batch`.)
- (Resolved in M3: Sharadar and ThetaData adapters added. Other vendors still raise a `ConfigError` when enabled.)
- **Calendar coverage.** Session checks use `exchange_calendars` XNYS, whose default history starts about 20 years
  back. Bars outside its coverage are reported as unchecked (info), not validated.
- **Unscheduled closures.** Market closures outside the calendar library's data (for example national days of
  mourning that the library may not model) would appear as missing sessions; review those issues manually.
- **Abnormal-return thresholds are heuristics.** A robust z of 10 and a 25% move catch data errors, not every
  genuine extreme move; genuine events (earnings gaps, biotech readouts) also trigger warnings by design.
- **Split detection uses a fixed ratio list** (2:1, 3:2, 1:10 and so on). Unusual ratios (for example 7:5) are
  reported as abnormal returns rather than split-like moves.
- **Dividend reconciliation** assumes the CRSP backward-adjustment convention with a 0.5% tolerance. Vendors that
  adjust differently (for example additive adjustment) will produce adjustment issues until a per-vendor
  convention is configured.
- **Spin-offs, rights issues and mergers** are not reconciled yet; their ex-dates may appear as adjustment issues.
- **Option checks use end-of-day snapshots.** Ask-below-intrinsic warnings can come from timestamp mismatch
  between the option quote and the underlying price; they are warnings, not critical.
- **Test fixtures are synthetic** (random-walk bars with planted defects). They verify code paths only and are
  never written to the data store or shown as market data.
