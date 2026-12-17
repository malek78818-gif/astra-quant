# Paper trading (M11)

Everything here is hypothetical. There is no broker connection anywhere in the code (guardrail tests check
dependencies, imports and order-routing names), accounts refuse `live_money=True`, and the database refuses any
fill row with `hypothetical = false`.

## Tables (schema `sim`, migration 0003)

- `paper_account`: name, initial cash, benchmark, cost model and label.
- `paper_order`: decision date, symbol, signed quantity, status (`pending`, `filled`, `expired`), reason and
  the signal that motivated it (if any).
- `paper_fill`: every fill, split and dividend with its price source (snapshot id or fixture label). The fill
  log is the single source of truth: cash and positions are always recomputed from it.
- `paper_mark`: daily close marks, equity, benchmark value and stale symbols.

## Daily cycle (`PaperLedger.process(session)`)

1. Splits and dividends with that ex-date are applied to existing positions.
2. Pending orders decided before the session fill at that session's published open, with the same slippage,
   commission and participation cap as the backtester. Sells go first. A partial fill leaves the rest pending.
   Orders that cannot fill (no bar, fewer than 5 sessions of volume history) expire after 3 sessions.
3. Positions are marked at the close. A symbol without a bar keeps its last close and is listed as stale.
4. The benchmark is valued as buy-and-hold from the first marked session.

Sessions must be processed in order; reprocessing a past session is refused.

## CLI

```
astra paper open my-test --cash 100000 --benchmark SPY
astra paper order <account_id> AAPL 50 --decided 2024-03-01
astra paper process <account_id> --date 2024-03-04 --snapshot <snapshot_id>
astra paper status <account_id>
```

`process` reads prices from a point-in-time snapshot, so a fill can only use a bar that had been published
by the snapshot's cutoff. `PaperLedger.orders_for_targets` turns target weights (for example from BULLISH
signals that passed risk limits) into orders sized on the decision-date close.
