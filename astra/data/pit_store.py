"""Point-in-time access to stored market data.

All research reads go through ``PointInTimeStore``. A query at ``as_of`` returns only rows that
(1) belong to the store's frozen snapshot and (2) were available at or before ``as_of``. When a value was
corrected later, the version known at ``as_of`` is returned. Corporate-action adjustments use only actions
known at ``as_of``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

import pandas as pd
from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from astra.core.errors import LookAheadError
from astra.data.corporate_actions import apply_adjustment, compute_factors
from astra.db import models as m

BAR_COLS = ["open", "high", "low", "close", "volume", "vwap"]


def _ts(x: datetime | str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(x)
    if t.tzinfo is None:
        raise ValueError("as_of must be timezone-aware (UTC recommended)")
    return t.tz_convert("UTC")


class PointInTimeStore:
    def __init__(self, session: Session, snapshot_id: str) -> None:
        snap = session.get(m.DataSnapshot, snapshot_id)
        if snap is None:
            raise KeyError(f"Unknown snapshot {snapshot_id}")
        self.s = session
        self.snapshot = snap
        self.batch_ids: list[str] = list(snap.batch_ids)
        self.cutoff = pd.Timestamp(snap.cutoff_available_at).tz_convert("UTC")

    # ----------------------------------------------------------------- guards
    def _check(self, as_of: datetime | str | pd.Timestamp) -> pd.Timestamp:
        t = _ts(as_of)
        if t > self.cutoff:
            raise LookAheadError(f"as_of {t} is after snapshot cutoff {self.cutoff}")
        return t

    def _visible(self, model: type[m.BarDaily] | type[m.CorporateAction] | type[m.Fundamental] |
                 type[m.OptionQuote], as_of: pd.Timestamp) -> ColumnElement[bool]:
        return and_(model.ingest_batch_id.in_(self.batch_ids), model.available_at <= as_of.to_pydatetime())

    # ----------------------------------------------------------------- identity
    def security_ids(self, symbols: Sequence[str], as_of: datetime | str | pd.Timestamp) -> dict[str, int]:
        d = self._check(as_of).tz_convert("America/New_York").date()
        q = select(m.SymbolHistory.symbol, m.SymbolHistory.security_id).where(
            m.SymbolHistory.symbol.in_([s.upper() for s in symbols]),
            m.SymbolHistory.valid_from <= d,
            or_(m.SymbolHistory.valid_to.is_(None), m.SymbolHistory.valid_to > d),
        )
        return {sym: sid for sym, sid in self.s.execute(q).all()}

    def universe(self, as_of: datetime | str | pd.Timestamp) -> pd.DataFrame:
        """Securities listed at ``as_of`` with data in the snapshot, INCLUDING ones delisted later."""
        t = self._check(as_of)
        d = t.tz_convert("America/New_York").date()
        has_bar = select(m.BarDaily.security_id).where(self._visible(m.BarDaily, t)).distinct().subquery()
        q = (
            select(m.Security.security_id, m.SymbolHistory.symbol, m.Security.asset_type, m.Security.delisted_at)
            .join(has_bar, has_bar.c.security_id == m.Security.security_id)
            .join(m.SymbolHistory, m.SymbolHistory.security_id == m.Security.security_id)
            .where(or_(m.Security.listed_at.is_(None), m.Security.listed_at <= d))
            .where(or_(m.Security.delisted_at.is_(None), m.Security.delisted_at > d))
            .where(m.SymbolHistory.valid_from <= d)
            .where(or_(m.SymbolHistory.valid_to.is_(None), m.SymbolHistory.valid_to > d))
            .order_by(m.SymbolHistory.symbol)
        )
        return pd.DataFrame(self.s.execute(q).all(), columns=["security_id", "symbol", "asset_type", "delisted_at"])

    # ----------------------------------------------------------------- bars
    def bars(self, symbols: Sequence[str], start: date | str, end: date | str,
             as_of: datetime | str | pd.Timestamp, adjustment: str = "none") -> pd.DataFrame:
        """Daily bars as known at ``as_of``. adjustment: 'none' | 'split' | 'total'."""
        t = self._check(as_of)
        ids = self.security_ids(symbols, t)
        if not ids:
            return pd.DataFrame(columns=["symbol", "security_id", "session_date", *BAR_COLS])
        b = m.BarDaily
        q = (
            select(b.security_id, b.session_date, b.open, b.high, b.low, b.close, b.volume, b.vwap,
                   b.quality_flags, b.provider, b.available_at, b.available_at_inferred, b.ingest_batch_id)
            .where(self._visible(b, t))
            .where(b.security_id.in_(list(ids.values())))
            .where(b.session_date.between(pd.Timestamp(start).date(), pd.Timestamp(end).date()))
            .order_by(b.security_id, b.session_date, b.available_at.desc(), b.id.desc())
            .ext(distinct_on(b.security_id, b.session_date))
        )
        df = pd.DataFrame(self.s.execute(q).mappings().all())
        if df.empty:
            return pd.DataFrame(columns=["symbol", "security_id", "session_date", *BAR_COLS])
        df["session_date"] = pd.to_datetime(df["session_date"])
        sym = {v: k for k, v in ids.items()}
        df.insert(0, "symbol", df["security_id"].map(sym))
        if adjustment == "none":
            return df.reset_index(drop=True)
        acts = self.corporate_actions(symbols, t)
        parts = []
        for sid, g in df.groupby("security_id", sort=True):
            # factors need every bar up to as_of (not just the window) to find the close before each ex-date
            full = self._closes(int(str(sid)), t)
            a = acts[acts["security_id"] == sid]
            res = compute_factors(full, a)
            adj = apply_adjustment(g, res.factors, adjustment)
            adj["adjustment_problems"] = "; ".join(res.problems) if res.problems else None
            parts.append(adj)
        return pd.concat(parts, ignore_index=True)

    def _closes(self, security_id: int, t: pd.Timestamp) -> pd.DataFrame:
        b = m.BarDaily
        q = (
            select(b.session_date, b.close)
            .where(self._visible(b, t), b.security_id == security_id)
            .order_by(b.session_date, b.available_at.desc(), b.id.desc())
            .ext(distinct_on(b.session_date))
        )
        return pd.DataFrame(self.s.execute(q).all(), columns=["session_date", "close"])

    # ----------------------------------------------------------------- corporate actions
    def corporate_actions(self, symbols: Sequence[str], as_of: datetime | str | pd.Timestamp) -> pd.DataFrame:
        t = self._check(as_of)
        ids = self.security_ids(symbols, t)
        c = m.CorporateAction
        q = (
            select(c.security_id, c.action_type, c.ex_date, c.ratio, c.amount, c.available_at, c.provider)
            .where(self._visible(c, t), c.security_id.in_(list(ids.values())))
            .order_by(c.security_id, c.action_type, c.ex_date, c.available_at.desc(), c.id.desc())
            .ext(distinct_on(c.security_id, c.action_type, c.ex_date))
        )
        cols = ["security_id", "action_type", "ex_date", "ratio", "amount", "available_at", "provider"]
        return pd.DataFrame(self.s.execute(q).all(), columns=cols)

    # ----------------------------------------------------------------- fundamentals
    def fundamentals(self, symbols: Sequence[str], as_of: datetime | str | pd.Timestamp,
                     line_items: Sequence[str] | None = None, latest_only: bool = True) -> pd.DataFrame:
        """Fundamental values as filed by ``as_of``. Restatements filed later are invisible."""
        t = self._check(as_of)
        ids = self.security_ids(symbols, t)
        f = m.Fundamental
        q = (
            select(f.security_id, f.fiscal_period, f.period_end, f.line_item, f.value, f.filed_at, f.restated,
                   f.available_at)
            .where(self._visible(f, t), f.security_id.in_(list(ids.values())))
        )
        if line_items:
            q = q.where(f.line_item.in_(list(line_items)))
        q = q.order_by(f.security_id, f.line_item, f.fiscal_period, f.available_at.desc(), f.id.desc()).ext(distinct_on(
            f.security_id, f.line_item, f.fiscal_period))
        cols = ["security_id", "fiscal_period", "period_end", "line_item", "value", "filed_at", "restated",
                "available_at"]
        df = pd.DataFrame(self.s.execute(q).all(), columns=cols)
        if df.empty or not latest_only:
            return df
        df = df.sort_values(["security_id", "line_item", "period_end"])
        return df.groupby(["security_id", "line_item"], as_index=False).tail(1).reset_index(drop=True)

    # ----------------------------------------------------------------- options
    def option_chain(self, underlying: str, as_of: datetime | str | pd.Timestamp) -> pd.DataFrame:
        """Latest observed quote per contract at or before ``as_of`` on the same NY trading date."""
        t = self._check(as_of)
        ids = self.security_ids([underlying], t)
        if not ids:
            return pd.DataFrame()
        day_start = t.tz_convert("America/New_York").normalize().tz_convert("UTC").to_pydatetime()
        q, c = m.OptionQuote, m.OptionContract
        stmt = (
            select(c.occ_symbol, c.option_right, c.strike, c.expiry, c.multiplier, c.style, q.quote_time, q.bid, q.ask,
                   q.bid_size, q.ask_size, q.volume, q.open_interest, q.oi_as_of, q.underlying_price, q.quality_flags,
                   q.provider)
            .join(c, c.contract_id == q.contract_id)
            .where(self._visible(q, t), c.underlying_id == next(iter(ids.values())), q.quote_time >= day_start,
                   c.expiry >= t.tz_convert("America/New_York").date())
            .order_by(q.contract_id, q.quote_time.desc(), q.available_at.desc())
            .ext(distinct_on(q.contract_id))
        )
        df = pd.DataFrame(self.s.execute(stmt).mappings().all())
        if not df.empty:
            df["origin"] = "observed"
        return df
