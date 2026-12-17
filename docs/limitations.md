# Known limitations

Updated at the end of every milestone.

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
- **Only a file provider.** Network adapters (Tiingo, Sharadar, SEC EDGAR, an options vendor) arrive in M3.
  Enabling one in config today raises a `ConfigError` instead of silently falling back to another source.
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
