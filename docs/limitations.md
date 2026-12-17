# Known limitations

Updated at the end of every milestone.

## Milestone 1 (foundations and data quality)

- **No database yet.** Issues and lineage live in memory on `DQReport` / `RawBatch`; persistence to
  `ops.dq_issue` and `ops.ingest_batch` arrives in M2.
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
