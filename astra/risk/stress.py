"""Stress tests: replay historical windows on today's positions, and hypothetical shocks with full option
revaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from astra.options.pricing import bsm_price


@dataclass(frozen=True)
class HistoricalScenario:
    name: str
    start: str
    end: str


DEFAULT_SCENARIOS = (
    HistoricalScenario("Global financial crisis (Lehman)", "2008-09-12", "2008-10-10"),
    HistoricalScenario("Flash crash 2010", "2010-05-05", "2010-05-07"),
    HistoricalScenario("US downgrade 2011", "2011-07-22", "2011-08-08"),
    HistoricalScenario("Volmageddon 2018", "2018-01-26", "2018-02-08"),
    HistoricalScenario("Q4 2018 selloff", "2018-10-03", "2018-12-24"),
    HistoricalScenario("COVID crash 2020", "2020-02-19", "2020-03-23"),
    HistoricalScenario("2022 rate shock", "2022-01-03", "2022-06-16"),
)


def historical_stress(positions: pd.Series, closes: pd.DataFrame, scenarios: tuple[HistoricalScenario, ...],
                      *, benchmark: str | None = None, betas: pd.Series | None = None) -> pd.DataFrame:
    """P&L of dollar ``positions`` (symbol -> market value) if each asset repeated its own total return over
    the window. An asset without prices in the window is proxied by beta x benchmark return (marked as proxy)
    when a benchmark and betas are given; otherwise it is reported as missing, never filled with zero."""
    rows = []
    for sc in scenarios:
        w = closes.loc[sc.start : sc.end]
        if w.empty:
            rows.append({"scenario": sc.name, "pnl": np.nan, "pnl_pct": np.nan, "missing": list(positions.index),
                         "proxied": [], "note": "no data in window"})
            continue
        bench_ret = float(w[benchmark].iloc[-1] / w[benchmark].iloc[0] - 1) if benchmark in w else np.nan
        pnl, missing, proxied = 0.0, [], []
        for sym, mv in positions.items():
            col = w[sym].dropna() if sym in w else pd.Series(dtype=float)
            if len(col) >= 2 and col.index[0] == w.index[0] and col.index[-1] == w.index[-1]:
                pnl += mv * float(col.iloc[-1] / col.iloc[0] - 1)
            elif betas is not None and sym in betas.index and np.isfinite(bench_ret):
                pnl += mv * float(betas.loc[sym]) * bench_ret  # type: ignore[call-overload]
                proxied.append(sym)
            else:
                missing.append(sym)
        gross = float(positions.abs().sum())
        rows.append({"scenario": sc.name, "start": sc.start, "end": sc.end, "pnl": pnl,
                     "pnl_pct": pnl / gross if gross else np.nan, "missing": missing, "proxied": proxied,
                     "note": "incomplete: missing assets excluded" if missing else ""})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class OptionPosition:
    underlying: str
    right: str
    strike: float
    years_to_expiry: float
    iv: float
    contracts: int
    multiplier: int = 100


@dataclass
class Shock:
    name: str
    equity: dict[str, float] = field(default_factory=dict)  # symbol -> return; "*" applies to every symbol
    vol_points: float = 0.0  # absolute change in implied volatility (0.10 = +10 points)
    days_forward: int = 0


def hypothetical_stress(stock: pd.Series, options: list[OptionPosition], spots: pd.Series, shocks: list[Shock],
                        rate: float = 0.0) -> pd.DataFrame:
    """Full revaluation: stocks move by the shock, options are repriced with BSM at the shocked spot and vol."""
    rows = []
    for sh in shocks:
        def move(sym: str, shock: Shock = sh) -> float:
            return shock.equity.get(sym, shock.equity.get("*", 0.0))

        stock_pnl = float(sum(mv * move(str(s)) for s, mv in stock.items()))
        opt_pnl = 0.0
        for o in options:
            s0 = float(spots[o.underlying])
            t1 = max(o.years_to_expiry - sh.days_forward / 365, 0.0)
            v0 = float(bsm_price(s0, o.strike, o.years_to_expiry, rate, 0.0, o.iv, o.right))  # type: ignore[arg-type]
            v1 = float(bsm_price(s0 * (1 + move(o.underlying)), o.strike, t1, rate, 0.0,
                                 max(o.iv + sh.vol_points, 0.01), o.right))  # type: ignore[arg-type]
            opt_pnl += (v1 - v0) * o.contracts * o.multiplier
        rows.append({"shock": sh.name, "stock_pnl": stock_pnl, "option_pnl": opt_pnl, "total_pnl": stock_pnl + opt_pnl})
    return pd.DataFrame(rows)


def standard_shocks() -> list[Shock]:
    return [Shock("Equities -10%", {"*": -0.10}), Shock("Equities -20%, vol +15", {"*": -0.20}, 0.15),
            Shock("Equities +10%, vol -5", {"*": 0.10}, -0.05), Shock("Vol +10 only", {}, 0.10),
            Shock("One week of decay", {}, 0.0, 7)]
