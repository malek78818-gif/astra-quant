"""Paper-trading ledger. Every order, fill and mark here is hypothetical; nothing is sent anywhere.

Fills follow the backtester's rules so paper results are comparable with backtests: an order created after the
close of session t fills at the open of the next session whose bar has been published, with the same slippage
and commission model. Orders that cannot fill (no bar, no volume history) expire after a set number of sessions.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from astra.backtest.costs import CostModel
from astra.core.errors import ForbiddenOperation
from astra.db import models as m

LABEL = "HYPOTHETICAL - simulated paper trading, no real orders"


@dataclass(frozen=True)
class Bar:
    open: float
    close: float
    volume: float


class PriceSource(Protocol):
    """Read-only market data as published at the time of the call."""

    label: str

    def bar(self, symbol: str, session: date) -> Bar | None: ...

    def history(self, symbol: str, before: date, n: int) -> pd.DataFrame: ...  # columns close, volume

    def split_ratio(self, symbol: str, session: date) -> float: ...

    def dividend(self, symbol: str, session: date) -> float: ...


class FramePriceSource:
    """Price source over in-memory frames (tests, or bars exported from a snapshot)."""

    def __init__(self, bars: pd.DataFrame, actions: pd.DataFrame | None = None, label: str = "frames") -> None:
        b = bars.copy()
        b["session_date"] = pd.to_datetime(b["session_date"]).dt.date
        self._b = b.set_index(["symbol", "session_date"]).sort_index()
        a = actions.copy() if actions is not None else pd.DataFrame(columns=["symbol", "action_type", "ex_date",
                                                                              "ratio", "amount"])
        a["ex_date"] = pd.to_datetime(a["ex_date"]).dt.date
        self._a = a
        self.label = label

    def bar(self, symbol: str, session: date) -> Bar | None:
        try:
            r = self._b.loc[(symbol, session)]  # type: ignore[index]
        except KeyError:
            return None
        return Bar(float(r["open"]), float(r["close"]), float(r["volume"]))

    def history(self, symbol: str, before: date, n: int) -> pd.DataFrame:
        if symbol not in self._b.index.get_level_values(0):
            return pd.DataFrame(columns=["close", "volume"])
        h = pd.DataFrame(self._b.loc[symbol])
        h = h[h.index < before]
        return pd.DataFrame(h[["close", "volume"]].tail(n))

    def _act(self, symbol: str, session: date, kinds: set[str], col: str) -> list[float]:
        a = self._a
        sel = a[(a["symbol"] == symbol) & (a["ex_date"] == session) & a["action_type"].str.lower().isin(kinds)]
        return [float(v) for v in sel[col]]

    def split_ratio(self, symbol: str, session: date) -> float:
        return float(np.prod(self._act(symbol, session, {"split", "reverse_split", "stock_split"}, "ratio") or [1.0]))

    def dividend(self, symbol: str, session: date) -> float:
        return float(sum(self._act(symbol, session, {"dividend", "cash_dividend", "special_dividend"}, "amount")))


class PaperLedger:
    def __init__(self, session: Session, account_id: str, prices: PriceSource, costs: CostModel | None = None,
                 max_participation: float | None = None) -> None:
        self.s = session
        acct = session.get(m.PaperAccount, account_id)
        if acct is None:
            raise KeyError(account_id)
        self.acct: m.PaperAccount = acct
        self.prices = prices
        cfg = dict(self.acct.config or {})
        self.costs = costs or CostModel(**cfg.get("costs", {}))
        if max_participation is not None:
            self.costs = CostModel(**{**self.costs.describe(), "max_participation": max_participation})

    # ------------------------------------------------------------------ accounts
    @staticmethod
    def open_account(session: Session, name: str, initial_cash: float, *, benchmark: str | None = None,
                     costs: CostModel | None = None, live_money: bool = False) -> str:
        if live_money:
            raise ForbiddenOperation("Paper accounts never use real money")
        aid = uuid.uuid4().hex
        session.add(m.PaperAccount(account_id=aid, name=name, initial_cash=initial_cash, benchmark=benchmark,
                                   config={"costs": (costs or CostModel()).describe(), "label": LABEL}))
        session.flush()
        return aid

    # ------------------------------------------------------------------ state
    def state(self, until: date | None = None) -> tuple[float, dict[str, float]]:
        """Cash and share positions from the fill log (the single source of truth)."""
        q = select(m.PaperFill).where(m.PaperFill.account_id == self.acct.account_id)
        if until is not None:
            q = q.where(m.PaperFill.session_date <= until)
        cash = float(self.acct.initial_cash)
        pos: dict[str, float] = {}
        for f in self.s.execute(q.order_by(m.PaperFill.fill_id)).scalars():
            if f.kind == "split":
                pos[f.symbol] = pos.get(f.symbol, 0.0) + f.qty
                continue
            if f.kind == "dividend":
                cash += f.price  # price holds the cash amount for dividend rows
                continue
            pos[f.symbol] = pos.get(f.symbol, 0.0) + f.qty
            cash -= f.qty * f.price + f.commission
        return cash, {k: v for k, v in pos.items() if abs(v) > 1e-9}

    # ------------------------------------------------------------------ orders
    def create_order(self, symbol: str, qty: float, decision_date: date, *, reason: str = "",
                     signal: dict[str, Any] | None = None, expires_after_sessions: int = 3) -> str:
        if qty == 0:
            raise ValueError("qty must be non-zero")
        oid = uuid.uuid4().hex
        self.s.add(m.PaperOrder(order_id=oid, account_id=self.acct.account_id, created_at=datetime.now(UTC),
                                decision_date=decision_date, symbol=symbol.upper(), qty=float(qty),
                                status="pending", reason=reason, signal=signal,
                                expires_after_sessions=expires_after_sessions))
        self.s.flush()
        return oid

    def orders_for_targets(self, targets: pd.Series, decision_date: date, *, reason: str = "rebalance") -> list[str]:
        """Orders that move today's positions to target weights, sized on the decision-date close."""
        cash, pos = self.state(decision_date)
        closes = {s: self.prices.bar(s, decision_date) for s in set(pos) | set(targets.index)}
        missing = [s for s, b in closes.items() if b is None]
        if missing:
            raise ValueError(f"no close on {decision_date} for {missing}; cannot size orders")
        px = {s: float(b.close) for s, b in closes.items() if b is not None}
        equity = cash + float(sum(q * px[s] for s, q in pos.items()))
        ids = []
        for s in sorted(set(pos) | set(targets.index)):
            want = float(np.trunc(float(targets.get(s, 0.0)) * equity / px[s]))
            delta = want - pos.get(s, 0.0)
            if delta != 0:
                ids.append(self.create_order(s, delta, decision_date, reason=reason))
        return ids

    # ------------------------------------------------------------------ daily processing
    def process(self, session: date) -> dict[str, Any]:
        """Corporate actions before the open, fills at the open, then the close mark for ``session``."""
        aid = self.acct.account_id
        if self.s.execute(select(m.PaperMark).where(m.PaperMark.account_id == aid,
                                                    m.PaperMark.session_date >= session)).first():
            raise ValueError(f"{session} is not after the last processed session")
        _, pos = self.state()
        for sym, q in pos.items():
            r = self.prices.split_ratio(sym, session)
            if r != 1.0:
                self.s.add(m.PaperFill(account_id=aid, session_date=session, symbol=sym, qty=q * (r - 1), price=0.0,
                                       reference_price=0.0, commission=0.0, slippage_bps=0.0, kind="split",
                                       price_source=self.prices.label))
            d = self.prices.dividend(sym, session)
            if d:
                self.s.add(m.PaperFill(account_id=aid, session_date=session, symbol=sym, qty=0.0, price=q * d,
                                       reference_price=d, commission=0.0, slippage_bps=0.0, kind="dividend",
                                       price_source=self.prices.label))
        self.s.flush()
        filled, expired, waiting = [], [], []
        pending = self.s.execute(select(m.PaperOrder).where(m.PaperOrder.account_id == aid,
                                                            m.PaperOrder.status == "pending",
                                                            m.PaperOrder.decision_date < session)
                                 .order_by(m.PaperOrder.created_at)).scalars().all()
        pending = sorted(pending, key=lambda o: 0 if o.qty < 0 else 1)  # sells first
        for o in pending:
            bar = self.prices.bar(o.symbol, session)
            hist = self.prices.history(o.symbol, session, 20)
            if bar is None or len(hist) < 5:
                age = len(pd.bdate_range(o.decision_date, session)) - 1
                if age >= o.expires_after_sessions:
                    o.status = "expired"
                    expired.append(o.order_id)
                else:
                    waiting.append(o.order_id)
                continue
            adv = float((hist["close"] * hist["volume"]).mean())
            vol = float(np.log(hist["close"]).diff().std(ddof=1))
            cap = np.floor(self.costs.max_participation * adv / bar.open)
            qty = float(np.sign(o.qty) * min(abs(o.qty), cap))
            if qty == 0:
                waiting.append(o.order_id)
                continue
            bps = self.costs.slippage_bps(qty * bar.open, adv, vol)
            px = bar.open * (1 + np.sign(qty) * bps / 1e4)
            self.s.add(m.PaperFill(order_id=o.order_id, account_id=aid, session_date=session, symbol=o.symbol,
                                   qty=qty, price=float(px), reference_price=bar.open,
                                   commission=self.costs.commission(qty), slippage_bps=float(bps), kind="fill",
                                   price_source=f"{self.prices.label}: open {session}"))
            if qty != o.qty:
                o.qty = o.qty - qty  # remainder stays pending
            else:
                o.status = "filled"
            filled.append(o.order_id)
        self.s.flush()
        cash, pos = self.state()
        marks, stale = {}, []
        for sym, q in pos.items():
            b = self.prices.bar(sym, session)
            if b is None:
                h = self.prices.history(sym, session, 1)
                px = float(h["close"].iloc[-1]) if len(h) else float("nan")
                stale.append(sym)
            else:
                px = b.close
            marks[sym] = {"shares": q, "price": px, "value": q * px}
        equity = cash + sum(v["value"] for v in marks.values())
        bench = self._benchmark_value(session)
        self.s.add(m.PaperMark(account_id=aid, session_date=session, cash=cash, positions=marks, equity=equity,
                               benchmark_value=bench, stale_symbols=stale, price_source=self.prices.label))
        self.s.flush()
        return {"session": str(session), "filled": filled, "expired": expired, "waiting": waiting,
                "equity": equity, "cash": cash, "stale": stale, "label": LABEL}

    def _benchmark_value(self, session: date) -> float | None:
        b = self.acct.benchmark
        if not b:
            return None
        first = self.s.execute(select(m.PaperMark.session_date).where(m.PaperMark.account_id == self.acct.account_id)
                               .order_by(m.PaperMark.session_date).limit(1)).scalar()
        start = first or session
        b0, b1 = self.prices.bar(b, start), self.prices.bar(b, session)
        if b0 is None or b1 is None:
            return None
        return float(self.acct.initial_cash) * b1.close / b0.close

    def equity_curve(self) -> pd.DataFrame:
        rows = self.s.execute(select(m.PaperMark).where(m.PaperMark.account_id == self.acct.account_id)
                              .order_by(m.PaperMark.session_date)).scalars().all()
        return pd.DataFrame([{"session_date": r.session_date, "equity": r.equity, "cash": r.cash,
                              "benchmark": r.benchmark_value, "stale": len(r.stale_symbols)} for r in rows])

    def fills(self) -> pd.DataFrame:
        rows = self.s.execute(select(m.PaperFill).where(m.PaperFill.account_id == self.acct.account_id)
                              .order_by(m.PaperFill.fill_id)).scalars().all()
        return pd.DataFrame([{c: getattr(r, c) for c in ("session_date", "symbol", "kind", "qty", "price",
                                                         "reference_price", "commission", "slippage_bps",
                                                         "price_source", "hypothetical")} for r in rows])


class StorePriceSource:
    """Prices from a point-in-time snapshot, read as of the snapshot cutoff (what had been published)."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.as_of = store.cutoff
        self.label = f"snapshot:{store.snapshot.snapshot_id}"

    def _bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        b = self.store.bars([symbol], start, end, as_of=self.as_of, adjustment="none")
        return pd.DataFrame(b)

    def bar(self, symbol: str, session: date) -> Bar | None:
        b = self._bars(symbol, session, session)
        if b.empty:
            return None
        r = b.iloc[0]
        return Bar(float(r["open"]), float(r["close"]), float(r["volume"]))

    def history(self, symbol: str, before: date, n: int) -> pd.DataFrame:
        start = (pd.Timestamp(before) - pd.Timedelta(days=int(n * 1.6) + 10)).date()
        end = (pd.Timestamp(before) - pd.Timedelta(days=1)).date()
        b = self._bars(symbol, start, end)
        if b.empty:
            return pd.DataFrame(columns=["close", "volume"])
        return pd.DataFrame(b.set_index("session_date")[["close", "volume"]].tail(n))

    def _acts(self, symbol: str, session: date) -> pd.DataFrame:
        a = pd.DataFrame(self.store.corporate_actions([symbol], self.as_of))
        if a.empty:
            return a
        return a[pd.to_datetime(a["ex_date"]).dt.date == session]

    def split_ratio(self, symbol: str, session: date) -> float:
        a = self._acts(symbol, session)
        if a.empty:
            return 1.0
        sel = a[a["action_type"].str.lower().isin({"split", "reverse_split", "stock_split"})]
        return float(np.prod(sel["ratio"].astype(float))) if len(sel) else 1.0

    def dividend(self, symbol: str, session: date) -> float:
        a = self._acts(symbol, session)
        if a.empty:
            return 0.0
        sel = a[a["action_type"].str.lower().isin({"dividend", "cash_dividend", "special_dividend"})]
        return float(sel["amount"].astype(float).sum())
