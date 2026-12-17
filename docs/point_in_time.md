# Storage, lineage and point-in-time access

## Flow

```
provider -> RawBatch (lineage stamped) -> QualityEngine -> IngestService -> PostgreSQL (append-only)
                                                               |
                                        create_snapshot(cutoff) -> PointInTimeStore(snapshot).bars/fundamentals/...(as_of)
```

## Availability time

Every market row stores `available_at`, the first moment the value could have been known, and
`available_at_inferred` (true when Astra had to infer it).

| Dataset | Source of `available_at` | Inferred rule when the source has none |
| --- | --- | --- |
| Daily bars | `available_at` column from the vendor | Session close 16:00 New York + 2 h publication lag |
| Corporate actions | `announced_at` (declaration date) | 00:00 New York on the ex-date |
| Fundamentals | `filed_at` (required) | Not allowed: rows without a filing time are rejected |
| Option quotes | `available_at` column | The quote timestamp |

The inferred rules are conservative for prices (vendors publish end-of-day data after the close), and they are
recorded on each row so studies can exclude inferred availability if they want to.

## Point-in-time reads

`PointInTimeStore(session, snapshot_id)` answers every query at a timezone-aware `as_of`:

* only rows from the snapshot's batches, and only rows with `available_at <= as_of`, are visible;
* when a value has several versions (a vendor correction), the latest version visible at `as_of` wins;
* `as_of` after the snapshot cutoff raises `LookAheadError`;
* split and dividend adjustments use only the corporate actions known at `as_of`
  (`adjustment='none' | 'split' | 'total'`);
* `universe(as_of)` includes securities that were delisted later, so backtests are not survivor-only;
* `fundamentals(as_of)` returns values as filed by `as_of`; restatements filed later stay invisible;
* `option_chain(underlying, as_of)` returns the latest observed quote per contract on that trading day, labelled
  `origin='observed'`.

A test (`test_results_do_not_change_when_future_data_arrives`) checks the core property: adding data that became
available later never changes an answer at an earlier `as_of`.

## Snapshots and data-quality gating

`create_snapshot(session, cutoff)` freezes the batches retrieved up to `cutoff` and records a content hash. It
refuses any batch with open critical data-quality issues. `record_override(batch_id, reason, approved_by, rules)`
records an explicit decision to use such a batch; the covered issues move to status `overridden` and stay visible.

## Adjustment convention

Backward adjustment, CRSP style: before an ex-date prices are multiplied by `1/ratio` for splits and by
`(C - D) / C` for a cash dividend `D`, where `C` is the unadjusted close of the previous session; volumes are
multiplied by `ratio`. The data-quality engine reconciles vendor adjusted prices against the same convention, and
a unit test checks that series adjusted by this module pass that independent reconciliation.

## Database

Schemas `ref`, `market`, `ops`, `research`; migrations in `migrations/` (Alembic, version table `ops.alembic_version`).

```bash
docker compose up -d db          # local PostgreSQL 16 (also creates astra_test)
export ASTRA_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra
astra db upgrade                 # apply migrations
```
