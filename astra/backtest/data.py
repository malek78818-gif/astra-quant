"""Market data for the backtester: unadjusted prices for accounting, explicit split and dividend events, and
delistings. Adjusted history handed to strategies is computed as of each decision date from events up to that
date only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from astra.data.corporate_actions import DIVIDEND_TYPES, SPLIT_TYPES

if TYPE_CHECKING:
    from astra.data.pit_store import PointInTimeStore


@dataclass
class MarketData:
    sessions: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray  # T x N unadjusted, NaN when there is no bar
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    split_ratio: np.ndarray  # new shares per old share on the ex-date, else 1
    dividend: np.ndarray  # cash per share (as paid, unadjusted) on the ex-date, else 0
    last_session: dict[str, pd.Timestamp]  # delisted names only
    delisting_return: dict[str, float]  # vendor delisting return where known
    data_source: str = "unspecified"

    def __post_init__(self) -> None:
        shape = (len(self.sessions), len(self.symbols))
        for name in ("open", "high", "low", "close", "volume", "split_ratio", "dividend"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        # Forward cumulative adjustment G: adjusted_as_of_t[s] = close[s] * G[t] / G[s] uses events <= t only.
        f = 1.0 / self.split_ratio
        prev_close = pd.DataFrame(self.close).ffill().shift(1).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            div_f = np.where(self.dividend > 0, (prev_close - self.dividend) / prev_close, 1.0)
        f = f * np.where(np.isfinite(div_f), div_f, 1.0)
        self._g = np.cumprod(f, axis=0)
        self._idx = {s: i for i, s in enumerate(self.symbols)}

    @property
    def n(self) -> int:
        return len(self.symbols)

    def col(self, symbol: str) -> int:
        return self._idx[symbol]

    def adjusted_close_as_of(self, t: int) -> np.ndarray:
        """Total-return adjusted closes for sessions 0..t, as an analyst would have computed them at t."""
        out: np.ndarray = self.close[: t + 1] * self._g[t] / self._g[: t + 1]
        return out

    @classmethod
    def from_frames(cls, bars: pd.DataFrame, actions: pd.DataFrame | None = None,
                    delistings: pd.DataFrame | None = None, *, data_source: str) -> MarketData:
        """``bars``: symbol, session_date, open, high, low, close, volume (unadjusted).
        ``actions``: symbol, action_type, ex_date, ratio, amount.
        ``delistings``: symbol, last_session, delisting_return (may be NaN)."""
        b = bars.copy()
        b["session_date"] = pd.to_datetime(b["session_date"])
        sessions = pd.DatetimeIndex(sorted(b["session_date"].unique()))
        symbols = sorted(b["symbol"].unique())

        def wide(col: str) -> np.ndarray:
            return (b.pivot_table(index="session_date", columns="symbol", values=col, aggfunc="last")
                    .reindex(index=sessions, columns=symbols).to_numpy(dtype=float))

        split = np.ones((len(sessions), len(symbols)))
        div = np.zeros((len(sessions), len(symbols)))
        if actions is not None and not actions.empty:
            pos = {d: i for i, d in enumerate(sessions)}
            for a in actions.to_dict("records"):
                sym = a["symbol"]
                if sym not in symbols:
                    continue
                ex = pd.Timestamp(a["ex_date"])
                i = pos.get(ex)
                if i is None:
                    nxt = sessions.searchsorted(ex)
                    if nxt >= len(sessions):
                        continue
                    i = int(nxt)  # ex-date on a non-session: applies at the next session
                j = symbols.index(sym)
                kind = str(a["action_type"]).lower()
                if kind in SPLIT_TYPES:
                    split[i, j] *= float(a["ratio"])
                elif kind in DIVIDEND_TYPES:
                    div[i, j] += float(a["amount"])
        last: dict[str, pd.Timestamp] = {}
        dret: dict[str, float] = {}
        if delistings is not None and not delistings.empty:
            for d in delistings.to_dict("records"):
                last[d["symbol"]] = pd.Timestamp(d["last_session"])
                r = d.get("delisting_return")
                if r is not None and pd.notna(r):
                    dret[d["symbol"]] = float(r)
        return cls(sessions, symbols, wide("open"), wide("high"), wide("low"), wide("close"), wide("volume"),
                   split, div, last, dret, data_source)


def market_data_from_store(store: PointInTimeStore, start: str | pd.Timestamp, end: str | pd.Timestamp,
                           *, symbols: list[str] | None = None) -> MarketData:
    """Build backtest data from a snapshot. The universe defaults to every security listed at ``start``,
    including ones that delist later, so the backtest is not limited to survivors.

    Bars, actions and delisting dates are read as of the end of the window; the strategy still sees only
    events dated on or before each decision (see :class:`HistoryView`).
    """
    as_of = pd.Timestamp(end).tz_localize("America/New_York") + pd.Timedelta(hours=23, minutes=59)
    as_of = min(as_of, store.cutoff)  # never read past the snapshot
    uni = store.universe(pd.Timestamp(start).tz_localize("America/New_York") + pd.Timedelta(hours=20))
    if symbols is None:
        symbols = sorted(uni["symbol"].unique())
    bars = store.bars(symbols, start, end, as_of=as_of, adjustment="none")
    acts = store.corporate_actions(symbols, as_of)
    if not acts.empty and "symbol" not in acts:
        id2sym = dict(zip(bars["security_id"], bars["symbol"], strict=False))
        acts["symbol"] = acts["security_id"].map(id2sym)
    dl = uni[uni["delisted_at"].notna() & uni["symbol"].isin(symbols)]
    delist = pd.DataFrame()
    if not dl.empty:
        last = bars.groupby("symbol")["session_date"].max()
        delist = pd.DataFrame({"symbol": dl["symbol"], "last_session": dl["symbol"].map(last),
                               "delisting_return": np.nan}).dropna(subset=["last_session"])
    return MarketData.from_frames(bars, acts, delist, data_source=f"snapshot:{store.snapshot.snapshot_id}")


class HistoryView:
    """What a strategy may see when deciding after the close of session ``t``: nothing later."""

    def __init__(self, data: MarketData, t: int) -> None:
        self._d = data
        self.t = t
        self.date = data.sessions[t]

    def adjusted_close(self, lookback: int | None = None) -> pd.DataFrame:
        a = self._d.adjusted_close_as_of(self.t)
        lo = 0 if lookback is None else max(0, self.t + 1 - lookback)
        return pd.DataFrame(a[lo:], index=self._d.sessions[lo : self.t + 1], columns=self._d.symbols)

    def close(self, lookback: int | None = None) -> pd.DataFrame:
        lo = 0 if lookback is None else max(0, self.t + 1 - lookback)
        return pd.DataFrame(self._d.close[lo : self.t + 1], index=self._d.sessions[lo : self.t + 1],
                            columns=self._d.symbols)

    def volume(self, lookback: int | None = None) -> pd.DataFrame:
        lo = 0 if lookback is None else max(0, self.t + 1 - lookback)
        return pd.DataFrame(self._d.volume[lo : self.t + 1], index=self._d.sessions[lo : self.t + 1],
                            columns=self._d.symbols)

    def tradable(self) -> list[str]:
        """Names with a bar today that are not on their final session."""
        out = []
        for j, s in enumerate(self._d.symbols):
            if np.isnan(self._d.close[self.t, j]):
                continue
            ls = self._d.last_session.get(s)
            if ls is not None and ls <= self.date:
                continue
            out.append(s)
        return out
