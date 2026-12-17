"""Event-driven daily equity backtester.

Timeline for session t:
  1. Before the open: splits change share counts; dividends are credited (debited for shorts) on the ex-date.
  2. At the open: orders decided after the close of t - delay are filled at the open price plus slippage.
     Orders are capped at a share of 20-day dollar volume; a name with no bar is not traded that day.
  3. At the close: positions are marked; short borrow is charged; a name on its last session is closed at
     the close times (1 + delisting return), or at the close if the vendor gave no return (reported).
  4. After the close, on rebalance days, the strategy sees data up to t only and sets target weights.

Accounting is in unadjusted prices and real share counts. All fills are hypothetical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from astra.backtest.costs import CostModel
from astra.backtest.data import HistoryView, MarketData


class Strategy(Protocol):
    name: str

    @property
    def params(self) -> dict[str, Any]: ...

    def target_weights(self, view: HistoryView) -> pd.Series: ...


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    rebalance_every: int = 21
    delay: int = 1  # sessions between decision (after close) and fill (at open)
    max_gross: float = 1.0
    allow_short: bool = False
    costs: CostModel = field(default_factory=CostModel)
    adv_window: int = 20
    min_adv_obs: int = 5


@dataclass
class BacktestResult:
    strategy: str
    params: dict[str, Any]
    config: BacktestConfig
    equity: pd.Series
    returns: pd.Series
    positions: pd.DataFrame  # shares at each close
    weights: pd.DataFrame  # market-value weights at each close
    trades: pd.DataFrame
    events: pd.DataFrame  # splits, dividends, delistings, unfilled orders
    data_source: str
    warnings: list[str] = field(default_factory=list)

    @property
    def hypothetical(self) -> bool:
        return True


def _trailing(arr: np.ndarray, t: int, n: int) -> np.ndarray:
    return arr[max(0, t - n) : t]


def run_backtest(strategy: Strategy, data: MarketData, config: BacktestConfig | None = None, *,
                 start: int | pd.Timestamp | None = None, end: int | pd.Timestamp | None = None) -> BacktestResult:
    """Run ``strategy`` from session ``start`` to ``end`` (inclusive). Earlier sessions are history only."""
    cfg = config or BacktestConfig()
    sessions = data.sessions
    t0 = 0 if start is None else (start if isinstance(start, int) else int(sessions.searchsorted(pd.Timestamp(start))))
    t1 = len(sessions) - 1 if end is None else (
        end if isinstance(end, int) else int(sessions.searchsorted(pd.Timestamp(end), side="right")) - 1)
    n = data.n
    shares = np.zeros(n)
    avg_cost = np.zeros(n)
    cash = cfg.initial_capital
    last_px = np.full(n, np.nan)
    if t0 > 0:
        last_px = pd.DataFrame(data.close[:t0]).ffill().to_numpy()[-1]
    pending: dict[int, np.ndarray] = {}  # fill session -> target weights
    dollar_vol = data.close * data.volume
    log_ret = np.diff(np.log(pd.DataFrame(data.close).ffill().to_numpy()), axis=0, prepend=np.nan)
    eq_hist, pos_hist, w_hist = [], [], []
    trades: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    warnings: list[str] = []
    ls_idx = {data.col(s): d for s, d in data.last_session.items()}
    decision_count = 0

    def fill(t: int, j: int, qty: float, px_ref: float, reason: str, requested: float) -> None:
        nonlocal cash
        if qty == 0:
            return
        notional = qty * px_ref
        adv = _trailing(dollar_vol[:, j], t, cfg.adv_window)
        adv = adv[np.isfinite(adv)]
        adv_d = float(adv.mean()) if len(adv) else 0.0
        vol = _trailing(log_ret[:, j], t, cfg.adv_window)
        vol = vol[np.isfinite(vol)]
        dvol = float(vol.std(ddof=1)) if len(vol) > 2 else float("nan")
        bps = cfg.costs.slippage_bps(notional, adv_d, dvol) if reason != "delisting" else cfg.costs.half_spread_bps
        px = px_ref * (1 + np.sign(qty) * bps / 1e4)
        comm = cfg.costs.commission(qty)
        fee = cfg.costs.sec_fee_per_dollar_sold * abs(notional) if qty < 0 else 0.0
        realized = 0.0
        old = shares[j]
        if old != 0 and np.sign(qty) != np.sign(old):
            closed = min(abs(qty), abs(old))
            realized = closed * (px - avg_cost[j]) * np.sign(old)
        new = old + qty
        if new == 0:
            avg_cost[j] = 0.0
        elif old == 0 or np.sign(new) != np.sign(old):
            avg_cost[j] = px
        elif np.sign(qty) == np.sign(old):
            avg_cost[j] = (avg_cost[j] * abs(old) + px * abs(qty)) / abs(new)
        shares[j] = new
        cash -= qty * px + comm + fee
        trades.append({"date": sessions[t], "symbol": data.symbols[j], "shares": qty, "requested": requested,
                       "ref_price": px_ref, "fill_price": px, "notional": abs(qty * px), "commission": comm,
                       "fees": fee, "slippage_cost": abs(qty) * abs(px - px_ref), "slippage_bps": bps,
                       "realized_pnl": realized - (comm + fee if realized != 0 else 0.0),
                       "closing": bool(old != 0 and np.sign(qty) != np.sign(old)), "reason": reason})

    for t in range(t0, t1 + 1):
        d = sessions[t]
        # 1. corporate actions before the open
        for j in np.nonzero(data.split_ratio[t] != 1)[0].tolist():
            r = data.split_ratio[t, j]
            if shares[j] != 0:
                events.append({"date": d, "symbol": data.symbols[j], "event": "split", "value": r,
                               "shares_before": shares[j]})
            shares[j] *= r
            avg_cost[j] /= r
            last_px[j] /= r
        for j in np.nonzero(data.dividend[t] > 0)[0].tolist():
            if shares[j] != 0:
                amt = shares[j] * data.dividend[t, j]
                cash += amt
                events.append({"date": d, "symbol": data.symbols[j], "event": "dividend", "value": amt,
                               "shares_before": shares[j]})
        # 2. fills at the open
        target = pending.pop(t, None)
        if target is not None:
            opens = data.open[t]
            mark = np.where(np.isfinite(opens), opens, last_px)
            equity_open = cash + float(np.nansum(shares * mark))
            orders: list[tuple[int, float]] = []
            for j in range(n):
                if not (np.isfinite(opens[j]) and opens[j] > 0):
                    if abs(target[j] * equity_open - shares[j] * np.nan_to_num(mark[j])) > 1e-6:
                        events.append({"date": d, "symbol": data.symbols[j], "event": "unfilled_no_bar",
                                       "value": target[j], "shares_before": shares[j]})
                    continue
                qty = float(np.trunc(target[j] * equity_open / opens[j])) - shares[j]
                if qty != 0:
                    orders.append((j, qty))
            # Reduce positions first so the cash they free is available to the buys.
            orders.sort(key=lambda o: 0 if o[1] * shares[o[0]] < 0 else 1)
            for j, qty in orders:
                adv = _trailing(dollar_vol[:, j], t, cfg.adv_window)
                adv = adv[np.isfinite(adv)]
                if len(adv) < cfg.min_adv_obs:
                    events.append({"date": d, "symbol": data.symbols[j], "event": "unfilled_no_volume_history",
                                   "value": qty, "shares_before": shares[j]})
                    continue
                cap = cfg.costs.max_participation * float(adv.mean()) / opens[j]
                filled = float(np.sign(qty) * min(abs(qty), np.floor(cap)))
                if filled != qty:
                    events.append({"date": d, "symbol": data.symbols[j], "event": "partial_fill_participation_cap",
                                   "value": qty - filled, "shares_before": shares[j]})
                fill(t, j, filled, float(opens[j]), "rebalance", qty)
        # 3. close: marks, borrow, delistings
        closes = data.close[t]
        last_px = np.where(np.isfinite(closes), closes, last_px)
        short_val = float(np.nansum(np.where(shares < 0, -shares * last_px, 0.0)))
        if short_val > 0:
            borrow = short_val * cfg.costs.borrow_bps_per_year / 1e4 / 252
            cash -= borrow
            events.append({"date": d, "symbol": "*", "event": "borrow_cost", "value": borrow, "shares_before": 0})
        for j, ls in ls_idx.items():
            if ls == d and shares[j] != 0:
                r = data.delisting_return.get(data.symbols[j])
                if r is None:
                    warnings.append(f"{data.symbols[j]} delisted on {d.date()} with no vendor delisting return; "
                                    "closed at the last price")
                px = float(last_px[j]) * (1 + (r or 0.0))
                events.append({"date": d, "symbol": data.symbols[j], "event": "delisting", "value": r,
                               "shares_before": shares[j]})
                fill(t, j, -shares[j], px, "delisting", -shares[j])
                last_px[j] = px
        mv = shares * np.nan_to_num(last_px)
        equity = cash + float(mv.sum())
        eq_hist.append(equity)
        pos_hist.append(shares.copy())
        w_hist.append(mv / equity if equity != 0 else mv * np.nan)
        # 4. decisions after the close
        if (t - t0) % cfg.rebalance_every == 0 and t + cfg.delay <= t1:
            view = HistoryView(data, t)
            w = strategy.target_weights(view).reindex(data.symbols).fillna(0.0).to_numpy(dtype=float)
            tradable = set(view.tradable())
            w = np.array([w[j] if data.symbols[j] in tradable else 0.0 for j in range(n)])
            if not cfg.allow_short and (w < 0).any():
                raise ValueError(f"{strategy.name} produced short weights but allow_short is False")
            gross = np.abs(w).sum()
            if gross > cfg.max_gross + 1e-12:
                w = w * cfg.max_gross / gross
            pending[t + cfg.delay] = w
            decision_count += 1
    idx = sessions[t0 : t1 + 1]
    eq = pd.Series(eq_hist, index=idx, name="equity")
    ret = eq.pct_change().fillna(eq.iloc[0] / cfg.initial_capital - 1)
    if decision_count == 0:
        warnings.append("The strategy never rebalanced in this window")
    return BacktestResult(
        strategy=strategy.name, params=dict(strategy.params), config=cfg, equity=eq, returns=ret,
        positions=pd.DataFrame(pos_hist, index=idx, columns=data.symbols),
        weights=pd.DataFrame(w_hist, index=idx, columns=data.symbols),
        trades=pd.DataFrame(trades), events=pd.DataFrame(events), data_source=data.data_source,
        warnings=sorted(set(warnings)),
    )
