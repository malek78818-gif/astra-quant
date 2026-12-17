"""Option strategy definitions, entry pricing from observed quotes, expiry payoffs and risk summaries.

Entry prices come from the analysed chain only: buys pay the ask and sells receive the bid (conservative), with
the mid shown for reference. A leg without a usable quote makes the strategy unpriceable; nothing is filled in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from astra.core.errors import DataIntegrityError
from astra.options.pricing import bsm_price

Kind = Literal["option", "stock"]


@dataclass(frozen=True)
class Leg:
    kind: Kind
    qty: int  # signed: positive long, negative short (contracts for options, shares for stock)
    right: Literal["C", "P"] | None = None
    strike: float | None = None
    expiry: date | None = None
    multiplier: int = 100

    def __post_init__(self) -> None:
        if self.kind == "option" and (self.right is None or self.strike is None or self.expiry is None):
            raise ValueError("option legs need right, strike and expiry")
        if self.qty == 0:
            raise ValueError("qty must be non-zero")


@dataclass(frozen=True)
class Strategy:
    name: str
    legs: tuple[Leg, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def expiries(self) -> list[date]:
        return sorted({lg.expiry for lg in self.legs if lg.expiry is not None})


def _opt(qty: int, right: Literal["C", "P"], k: float, exp: date) -> Leg:
    return Leg("option", qty, right, float(k), exp)


def long_call(k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("long call", (_opt(n, "C", k, exp),))


def long_put(k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("long put", (_opt(n, "P", k, exp),))


def vertical(right: Literal["C", "P"], long_k: float, short_k: float, exp: date, n: int = 1) -> Strategy:
    kind = {("C", True): "bull call", ("C", False): "bear call", ("P", True): "bull put", ("P", False): "bear put"}
    bullish = long_k < short_k  # buying the lower strike is bullish for calls and puts alike
    return Strategy(f"{kind[(right, bullish)]} vertical", (_opt(n, right, long_k, exp), _opt(-n, right, short_k, exp)))


def calendar(right: Literal["C", "P"], k: float, near: date, far: date, n: int = 1) -> Strategy:
    if far <= near:
        raise ValueError("far expiry must be after near expiry")
    return Strategy("calendar", (_opt(-n, right, k, near), _opt(n, right, k, far)))


def diagonal(right: Literal["C", "P"], near_k: float, far_k: float, near: date, far: date, n: int = 1) -> Strategy:
    if far <= near:
        raise ValueError("far expiry must be after near expiry")
    return Strategy("diagonal", (_opt(-n, right, near_k, near), _opt(n, right, far_k, far)))


def iron_condor(put_long: float, put_short: float, call_short: float, call_long: float, exp: date,
                n: int = 1) -> Strategy:
    if not put_long < put_short < call_short < call_long:
        raise ValueError("strikes must satisfy put_long < put_short < call_short < call_long")
    return Strategy("iron condor", (_opt(n, "P", put_long, exp), _opt(-n, "P", put_short, exp),
                                    _opt(-n, "C", call_short, exp), _opt(n, "C", call_long, exp)))


def covered_call(k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("covered call", (Leg("stock", 100 * n), _opt(-n, "C", k, exp)),
                    ("Short call may be assigned early, especially before an ex-dividend date",))


def cash_secured_put(k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("cash-secured put", (_opt(-n, "P", k, exp),),
                    ("Cash equal to strike x 100 per contract is held against assignment",))


def straddle(k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("long straddle", (_opt(n, "C", k, exp), _opt(n, "P", k, exp)))


def strangle(put_k: float, call_k: float, exp: date, n: int = 1) -> Strategy:
    return Strategy("long strangle", (_opt(n, "P", put_k, exp), _opt(n, "C", call_k, exp)))


@dataclass
class PricedStrategy:
    strategy: Strategy
    underlying_price: float
    entry_cost: float  # cash paid at entry (negative = credit), executable prices, incl. multiplier
    entry_cost_mid: float
    greeks: dict[str, float]
    leg_quotes: pd.DataFrame
    warnings: list[str]


def price_strategy(strategy: Strategy, analysed: pd.DataFrame, *, allow_illiquid: bool = False) -> PricedStrategy:
    """Look up each option leg in an analysed chain (see :func:`astra.options.chain.analyse_chain`)."""
    s = float(analysed["underlying_price"].iloc[0])
    cost = cost_mid = 0.0
    greeks = dict.fromkeys(("delta", "gamma", "vega", "theta"), 0.0)
    rows, warnings = [], []
    exp_col = pd.to_datetime(analysed["expiry"]).dt.date
    for lg in strategy.legs:
        if lg.kind == "stock":
            cost += lg.qty * s
            cost_mid += lg.qty * s
            greeks["delta"] += lg.qty
            warnings.append("Stock leg priced at the chain's underlying reference price, not an executable quote")
            continue
        m = analysed[(exp_col == lg.expiry) & (analysed["right"] == lg.right) & (analysed["strike"] == lg.strike)]
        if m.empty:
            raise DataIntegrityError(f"no observed quote for {lg.right} {lg.strike} {lg.expiry}")
        q = m.iloc[0]
        if not bool(q["liquid"]):
            msg = f"{lg.right} {lg.strike} {lg.expiry} fails liquidity rules ({q['flags']})"
            if not allow_illiquid:
                raise DataIntegrityError(msg)
            warnings.append(msg)
        px = q["ask"] if lg.qty > 0 else q["bid"]
        cost += lg.qty * lg.multiplier * float(px)
        cost_mid += lg.qty * lg.multiplier * float(q["mid"])
        for g in greeks:
            val = q.get(g)
            if val is not None and pd.notna(val):
                greeks[g] += lg.qty * lg.multiplier * float(val)
        rows.append({"right": lg.right, "strike": lg.strike, "expiry": lg.expiry, "qty": lg.qty, "bid": q["bid"],
                     "ask": q["ask"], "mid": q["mid"], "iv": q["iv"], "fill": px})
    return PricedStrategy(strategy, s, float(cost), float(cost_mid), greeks, pd.DataFrame(rows), warnings)


def value_at(strategy: Strategy, prices: np.ndarray, *, at: date, rate: float = 0.0,
             leg_vols: dict[Leg, float] | None = None) -> np.ndarray:
    """Position value (incl. multiplier) at date ``at`` across underlying ``prices``. Legs expiring on ``at``
    are worth intrinsic; later legs are valued with BSM at ``leg_vols`` (a model value, not a quote)."""
    v = np.zeros_like(prices, dtype=float)
    for lg in strategy.legs:
        if lg.kind == "stock":
            v += lg.qty * prices
            continue
        assert lg.expiry is not None and lg.strike is not None and lg.right is not None
        if lg.expiry <= at:
            w = 1 if lg.right == "C" else -1
            v += lg.qty * lg.multiplier * np.maximum(w * (prices - lg.strike), 0.0)
        else:
            if not leg_vols or lg not in leg_vols:
                raise ValueError("later-dated legs need a volatility in leg_vols")
            t = (lg.expiry - at).days / 365.0
            v += lg.qty * lg.multiplier * bsm_price(prices, lg.strike, t, rate, 0.0, leg_vols[lg], lg.right)
    return v


def risk_profile(priced: PricedStrategy, *, at: date | None = None, vol_for_pop: float | None = None,
                 years_to_at: float | None = None, rate: float = 0.0, leg_vols: dict[Leg, float] | None = None,
                 grid_points: int = 4001) -> dict[str, object]:
    """Max profit and loss, breakevens, capital at risk, and (optionally) a lognormal probability of profit.

    ``at`` defaults to the first expiry. Unbounded profit or loss is reported as +/- inf.
    """
    strat = priced.strategy
    at = at or strat.expiries[0]
    s0 = priced.underlying_price
    strikes = [lg.strike for lg in strat.legs if lg.strike is not None]
    hi = max([s0, *strikes]) * 3
    grid = np.linspace(0.0, hi, grid_points)
    pnl = value_at(strat, grid, at=at, rate=rate, leg_vols=leg_vols) - priced.entry_cost
    slope_hi = (pnl[-1] - pnl[-2]) / (grid[-1] - grid[-2])
    max_profit = float("inf") if slope_hi > 1e-9 else float(pnl.max())
    max_loss = float("-inf") if slope_hi < -1e-9 else float(pnl.min())
    sign = np.sign(pnl)
    idx = np.where(np.diff(sign) != 0)[0]
    be = [float(grid[i] - pnl[i] * (grid[i + 1] - grid[i]) / (pnl[i + 1] - pnl[i])) for i in idx
          if pnl[i + 1] != pnl[i]]
    out: dict[str, object] = {"max_profit": max_profit, "max_loss": max_loss, "breakevens": be,
                              "entry_cost": priced.entry_cost, "entry_cost_mid": priced.entry_cost_mid,
                              "evaluated_at": at}
    if strat.name == "cash-secured put":
        lg = strat.legs[0]
        assert lg.strike is not None
        out["capital_required"] = abs(lg.qty) * lg.multiplier * lg.strike + priced.entry_cost
    elif strat.name == "covered call":
        out["capital_required"] = priced.entry_cost
    else:
        out["capital_required"] = -max_loss if np.isfinite(max_loss) else float("inf")
    if vol_for_pop is not None and years_to_at is not None and years_to_at > 0:
        mu = np.log(s0) + (rate - 0.5 * vol_for_pop**2) * years_to_at
        sd = vol_for_pop * np.sqrt(years_to_at)
        z = (np.log(np.maximum(grid[1:], 1e-12)) - mu) / sd
        dens = np.diff(norm.cdf(np.concatenate([[-np.inf], z])))
        out["prob_profit_model"] = float(dens[pnl[1:] > 0].sum())
        out["prob_profit_note"] = "Risk-neutral lognormal at the given volatility; a model figure, not a forecast"
    return out
