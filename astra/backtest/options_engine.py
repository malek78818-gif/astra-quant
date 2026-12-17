"""Options backtests on observed historical chains.

Rules:
- Prices come only from observed quotes. Orders decided on session t fill at the quotes of the next session on
  which every leg is quoted (buys at the ask, sells at the bid, plus an optional share of the spread). A leg with
  no quote means no fill; nothing is interpolated.
- Positions are marked at the mid each day; a conservative liquidation value (longs at bid, shorts at ask) is
  reported beside it. A contract without a quote keeps its last mark and is counted as stale.
- Expiry: in-the-money contracts (by at least 0.01 against the underlying close) are exercised or assigned.
  Physical settlement turns them into stock, which is sold or covered at the next open with equity slippage;
  cash settlement pays intrinsic value.
- Early exercise: before an ex-dividend date, short in-the-money calls whose extrinsic value is below the
  dividend are assumed assigned, and long ones are exercised. Short in-the-money options whose extrinsic value
  falls below ``early_assignment_extrinsic`` are assumed assigned.
- A position held into an underlying split is closed the session before the ex-date, because OCC contract
  adjustments are not modelled.
All fills are hypothetical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from astra.core.errors import DataIntegrityError
from astra.options.strategies import Leg, Strategy


@dataclass(frozen=True)
class OptionCosts:
    commission_per_contract: float = 0.65
    spread_fraction: float = 0.0  # extra cost as a share of the quoted spread on top of crossing it
    stock_slippage_bps: float = 5.0
    stock_commission_per_share: float = 0.005


@dataclass(frozen=True)
class OptionBacktestConfig:
    initial_capital: float = 100_000.0
    settlement: Literal["physical", "cash"] = "physical"
    early_assignment_extrinsic: float = 0.05
    costs: OptionCosts = field(default_factory=OptionCosts)
    max_fill_lag: int = 3  # sessions to wait for every leg to be quoted before cancelling an order


@dataclass
class UnderlyingData:
    """Unadjusted underlying bars with dividend and split events (ex-dates)."""

    bars: pd.DataFrame  # index session date; columns open, close
    dividends: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # ex_date -> amount
    splits: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # ex_date -> ratio


class ChainView:
    """The chain and positions a strategy sees after the close of one session."""

    def __init__(self, day: pd.Timestamp, chain: pd.DataFrame, underlying_close: float,
                 open_trades: dict[int, dict[str, Any]]) -> None:
        self.date = day
        self.chain = chain
        self.underlying_close = underlying_close
        self.open_trades = open_trades


class OptionStrategy(Protocol):
    name: str

    @property
    def params(self) -> dict[str, Any]: ...

    def entry(self, view: ChainView) -> Strategy | None: ...

    def exit(self, view: ChainView, trade: dict[str, Any]) -> str | None: ...


@dataclass
class OptionBacktestResult:
    strategy: str
    params: dict[str, Any]
    equity: pd.Series  # marked at mid
    liquidation_equity: pd.Series  # longs at bid, shorts at ask
    trades: pd.DataFrame  # one row per closed strategy trade
    fills: pd.DataFrame
    events: pd.DataFrame
    data_source: str
    warnings: list[str]

    @property
    def hypothetical(self) -> bool:
        return True


def _key(right: str, strike: float, expiry: date) -> tuple[str, float, date]:
    return (right, float(strike), expiry)


def run_options_backtest(strategy: OptionStrategy, chains: pd.DataFrame, underlying: UnderlyingData,
                         config: OptionBacktestConfig | None = None, *, data_source: str,
                         entry_every: int = 5, max_open_trades: int = 1) -> OptionBacktestResult:
    """``chains``: one row per contract per session with quote_date, right, strike, expiry, bid, ask
    (and optionally open_interest, volume, origin). Rows marked with an origin other than 'observed' are refused."""
    cfg = config or OptionBacktestConfig()
    if "origin" in chains and (chains["origin"] != "observed").any():
        raise DataIntegrityError("options backtests accept observed quotes only")
    ch = chains.copy()
    ch["quote_date"] = pd.to_datetime(ch["quote_date"]).dt.normalize()
    ch["expiry"] = pd.to_datetime(ch["expiry"]).dt.date
    ch["strike"] = ch["strike"].astype(float)
    ch["mid"] = (ch["bid"] + ch["ask"]) / 2
    by_day: dict[Any, pd.DataFrame] = {
        d: g.set_index(["right", "strike", "expiry"]) for d, g in ch.groupby("quote_date")
    }
    bars = underlying.bars.sort_index()
    if not by_day:
        raise DataIntegrityError("no chain quotes supplied")
    first = pd.Timestamp(min(pd.DatetimeIndex(list(by_day))))
    sessions = [d for d in bars.index if d >= first]  # sessions without a chain still mark, settle and sell stock
    div = underlying.dividends.copy()
    div.index = pd.to_datetime(div.index)
    spl = underlying.splits.copy()
    spl.index = pd.to_datetime(spl.index)
    c = cfg.costs

    cash = cfg.initial_capital
    stock = 0.0
    legs: dict[tuple[str, float, date], dict[str, Any]] = {}  # open option legs keyed by contract
    trades: dict[int, dict[str, Any]] = {}
    closed: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    warnings: set[str] = set()
    pending: list[dict[str, Any]] = []  # orders: {"kind": "open"/"close", "trade": id, "legs": [...], "age": n}
    eq, liq = [], []
    next_id = 0
    stock_lots: list[tuple[dict[str, Any], float]] = []  # settlement stock and the trade it belongs to

    def quote(day: pd.Timestamp, k: tuple[str, float, date]) -> pd.Series | None:
        g = by_day.get(day)
        if g is None or k not in g.index:
            return None
        q = g.loc[k]  # type: ignore[index]
        return q.iloc[0] if isinstance(q, pd.DataFrame) else q

    def liquidate_stock(day: pd.Timestamp, px: float) -> None:
        """Sell or cover settlement stock at ``px`` with slippage; proceeds go to the owning trades."""
        nonlocal cash, stock, stock_lots
        for tr, shares in stock_lots:
            fill_px = px * (1 - np.sign(shares) * c.stock_slippage_bps / 1e4)
            comm = abs(shares) * c.stock_commission_per_share
            flow = shares * fill_px - comm
            cash += flow
            tr["cash_flow"] += flow
            tr["costs"] += comm + abs(shares) * abs(fill_px - px)
            tr["pnl"] = tr["cash_flow"]
            fills.append({"date": day, "instrument": "stock", "qty": -shares, "price": fill_px,
                          "commission": comm, "reason": "liquidate_settlement_stock", "trade": tr["id"]})
        stock = 0.0
        stock_lots = []

    def settle_leg(day: pd.Timestamp, k: tuple[str, float, date], spot: float, reason: str) -> None:
        nonlocal cash, stock
        lg = legs.pop(k)
        right, strike, _ = k
        intrinsic = max(spot - strike, 0.0) if right == "C" else max(strike - spot, 0.0)
        n = lg["qty"] * lg["multiplier"]
        tr = trades[lg["trade"]]
        if intrinsic >= 0.01:
            if cfg.settlement == "cash":
                cash += n * intrinsic
                tr["cash_flow"] += n * intrinsic
            else:
                shares = n if right == "C" else -n  # long call / short put receive stock
                cash -= shares * strike
                tr["cash_flow"] -= shares * strike
                tr["stock_from_settlement"] += shares
                stock += shares
                stock_lots.append((tr, shares))
            events.append({"date": day, "event": reason, "contract": k, "qty": lg["qty"], "intrinsic": intrinsic})
        else:
            events.append({"date": day, "event": "expired_worthless" if reason == "expiry" else reason,
                           "contract": k, "qty": lg["qty"], "intrinsic": 0.0})
        tr["legs_open"] -= 1

    def close_trade_if_done(day: pd.Timestamp, tid: int) -> None:
        tr = trades[tid]
        if tr["legs_open"] == 0 and tid in trades:
            tr["exit_date"] = day
            tr["pnl"] = tr["cash_flow"]  # updated again if settlement stock is sold later
            closed.append(tr)
            del trades[tid]

    for i, day in enumerate(sessions):
        bar = bars.loc[day]
        spot_close, spot_open = float(bar["close"]), float(bar["open"])
        # holders at the previous close get (or owe) the dividend, then settlement stock is sold at the open
        if day in div.index and stock != 0:
            for tr, shares in stock_lots:
                amt = shares * float(div.loc[day])
                cash += amt
                tr["cash_flow"] += amt
            events.append({"date": day, "event": "dividend_on_settlement_stock", "amount": stock * float(div.loc[day])})
        if stock != 0:
            liquidate_stock(day, spot_open)
        # fills
        still: list[dict[str, Any]] = []
        for o in pending:
            qs = [quote(day, _key(lg.right or "", lg.strike or 0.0, lg.expiry)) for lg in o["legs"]
                  if lg.expiry is not None]
            if any(q is None for q in qs):
                o["age"] += 1
                if o["age"] > cfg.max_fill_lag:
                    events.append({"date": day, "event": f"{o['kind']}_order_cancelled_missing_quotes",
                                   "trade": o["trade"]})
                    if o["kind"] == "open":
                        trades.pop(o["trade"], None)
                else:
                    still.append(o)
                continue
            tr = trades[o["trade"]]
            for lg, q in zip(o["legs"], qs, strict=True):
                assert q is not None
                spread = float(q["ask"] - q["bid"])
                px = float(q["ask"]) + c.spread_fraction * spread if lg.qty > 0 else max(
                    float(q["bid"]) - c.spread_fraction * spread, 0.0)
                comm = abs(lg.qty) * c.commission_per_contract
                flow = -lg.qty * lg.multiplier * px - comm
                cash += flow
                tr["cash_flow"] += flow
                tr["costs"] += comm + abs(lg.qty) * lg.multiplier * (px - float(q["mid"])) * np.sign(lg.qty)
                k = _key(lg.right or "", lg.strike or 0.0, lg.expiry)
                if o["kind"] == "open":
                    legs[k] = {"qty": lg.qty, "multiplier": lg.multiplier, "trade": o["trade"],
                               "mark": float(q["mid"]), "mark_date": day}
                    tr["legs_open"] += 1
                else:
                    legs.pop(k, None)
                    tr["legs_open"] -= 1
                fills.append({"date": day, "instrument": k, "qty": lg.qty, "price": px, "mid": float(q["mid"]),
                              "commission": comm, "reason": o["kind"], "trade": o["trade"]})
            if o["kind"] == "open":
                tr["entry_date"] = day
                tr["entry_cash_flow"] = tr["cash_flow"]
            else:
                tr["exit_reason"] = o["reason"]
                close_trade_if_done(day, o["trade"])
        pending = still
        # marks
        stale = 0
        mark_total = liq_total = 0.0
        for k, lg in legs.items():
            q = quote(day, k)
            if q is not None:
                lg["mark"], lg["mark_date"] = float(q["mid"]), day
                lg["liq"] = float(q["bid"]) if lg["qty"] > 0 else float(q["ask"])
            else:
                stale += 1
            n = lg["qty"] * lg["multiplier"]
            mark_total += n * lg["mark"]
            liq_total += n * lg.get("liq", lg["mark"])
        if stale:
            events.append({"date": day, "event": "stale_marks", "count": stale})
        # expiry and early exercise / assignment (after the close)
        nxt = sessions[i + 1] if i + 1 < len(sessions) else None
        upcoming_div = float(div.loc[nxt]) if nxt is not None and nxt in div.index else 0.0
        for k in list(legs):
            right, strike, exp = k
            lg = legs[k]
            if exp <= day.date():
                tid = lg["trade"]
                settle_leg(day, k, spot_close, "expiry")
                close_trade_if_done(day, tid)
                continue
            intrinsic = max(spot_close - strike, 0.0) if right == "C" else max(strike - spot_close, 0.0)
            extrinsic = lg["mark"] - intrinsic
            if intrinsic <= 0:
                continue
            if right == "C" and upcoming_div > 0 and extrinsic < upcoming_div:
                tid = lg["trade"]
                settle_leg(day, k, spot_close, "early_exercise_before_dividend" if lg["qty"] > 0
                           else "early_assignment_before_dividend")
                close_trade_if_done(day, tid)
            elif lg["qty"] < 0 and extrinsic < cfg.early_assignment_extrinsic:
                tid = lg["trade"]
                settle_leg(day, k, spot_close, "early_assignment_low_extrinsic")
                close_trade_if_done(day, tid)
        # splits: flatten before the ex-date
        if nxt is not None and nxt in spl.index and legs:
            warnings.add("Positions were closed before a split because OCC contract adjustments are not modelled")
            for tid in {lg["trade"] for lg in legs.values()}:
                pending.append({"kind": "close", "trade": tid, "reason": "pre_split",
                                "legs": _closing_legs(legs, tid), "age": 0})
        # equity
        mark_total = sum(lg["qty"] * lg["multiplier"] * lg["mark"] for lg in legs.values())
        liq_total = sum(lg["qty"] * lg["multiplier"] * lg.get("liq", lg["mark"]) for lg in legs.values())
        eq.append(cash + mark_total + stock * spot_close)
        liq.append(cash + liq_total + stock * spot_close)
        # decisions
        view = ChainView(day, ch[ch["quote_date"] == day] if day in by_day else ch.iloc[0:0], spot_close,
                         {tid: dict(tr) for tid, tr in trades.items()})
        closing_now = {o["trade"] for o in pending if o["kind"] == "close"}
        for tid, tr in list(trades.items()):
            if tid in closing_now or tr["legs_open"] == 0:
                continue
            tr["mark_value"] = sum(lg["qty"] * lg["multiplier"] * lg["mark"] for lg in legs.values()
                                   if lg["trade"] == tid)
            tr["days_to_expiry"] = min((k[2] - day.date()).days for k, lg in legs.items() if lg["trade"] == tid)
            reason = strategy.exit(view, tr)
            if reason:
                pending.append({"kind": "close", "trade": tid, "reason": reason,
                                "legs": _closing_legs(legs, tid), "age": 0})
        if i % entry_every == 0 and len(trades) < max_open_trades and nxt is not None:
            strat = strategy.entry(view)
            if strat is not None:
                if any(lg.kind == "stock" for lg in strat.legs):
                    raise ValueError("stock legs are not supported in options backtests yet")
                trades[next_id] = {"id": next_id, "strategy": strat.name, "decided": day, "cash_flow": 0.0,
                                   "costs": 0.0, "legs_open": 0, "stock_from_settlement": 0.0,
                                   "legs": [(lg.right, lg.strike, lg.expiry, lg.qty) for lg in strat.legs]}
                pending.append({"kind": "open", "trade": next_id, "legs": list(strat.legs), "age": 0,
                                "reason": "entry"})
                next_id += 1
    idx = pd.DatetimeIndex(sessions)
    if trades:
        warnings.add(f"{len(trades)} trade(s) still open at the end; equity includes them at mid")
    tr_df = pd.DataFrame(closed)
    if not tr_df.empty:
        tr_df["return_on_entry"] = tr_df["pnl"] / tr_df["entry_cash_flow"].abs()
    return OptionBacktestResult(strategy.name, dict(strategy.params), pd.Series(eq, idx, name="equity"),
                                pd.Series(liq, idx, name="liquidation_equity"), tr_df, pd.DataFrame(fills),
                                pd.DataFrame(events), data_source, sorted(warnings))


def _closing_legs(legs: dict[tuple[str, float, date], dict[str, Any]], tid: int) -> list[Leg]:
    return [Leg("option", -lg["qty"], k[0], k[1], k[2], lg["multiplier"])  # type: ignore[arg-type]
            for k, lg in legs.items() if lg["trade"] == tid]


def chains_from_store(store: Any, underlying: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily observed chains for ``underlying`` as known at 23:59 New York on each session."""
    frames = []
    for d in sessions:
        as_of = pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=23, minutes=59)
        c = store.option_chain(underlying, as_of)
        if c.empty:
            continue
        c = c.rename(columns={"option_right": "right"})
        c["quote_date"] = pd.Timestamp(d).normalize()
        frames.append(c)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
