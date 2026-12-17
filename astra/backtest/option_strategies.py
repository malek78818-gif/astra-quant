"""Rule-based option strategies for chain backtests. Examples for testing the engine, not recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from astra.backtest.options_engine import ChainView
from astra.options.chain import MarketInputs
from astra.options.iv import implied_vol
from astra.options.pricing import bsm_greeks
from astra.options.strategies import Strategy, iron_condor, vertical


def pick_expiry(chain: pd.DataFrame, day: pd.Timestamp, target_dte: int, min_dte: int, max_dte: int) -> Any:
    exps = pd.Series(pd.to_datetime(chain["expiry"]).dt.date.unique())
    dte = exps.map(lambda e: (e - day.date()).days)
    ok = exps[(dte >= min_dte) & (dte <= max_dte)]
    if ok.empty:
        return None
    return ok.iloc[int((ok.map(lambda e: (e - day.date()).days) - target_dte).abs().argmin())]


def with_deltas(chain: pd.DataFrame, spot: float, day: pd.Timestamp, market: MarketInputs) -> pd.DataFrame:
    """European IV and delta from the mid of each quote (fast approximation for strike selection only)."""
    out = chain.copy()
    t = np.array([((pd.Timestamp(e) - day.normalize()).days) / 365.0 for e in out["expiry"]])
    mid = ((out["bid"] + out["ask"]) / 2).to_numpy(dtype=float)
    deltas = []
    for m_, k, tt, r in zip(mid, out["strike"].to_numpy(dtype=float), t, out["right"], strict=True):
        iv = implied_vol(float(m_), spot, float(k), float(tt), market.rate, r, q=market.dividend_yield)
        deltas.append(float(bsm_greeks(spot, k, tt, market.rate, market.dividend_yield, iv.vol, r)["delta"])
                      if iv.ok else np.nan)
    out["delta"] = deltas
    return out


def _nearest(df: pd.DataFrame, target: float) -> float | None:
    d = df.dropna(subset=["delta"])
    if d.empty:
        return None
    return float(d.iloc[int((d["delta"] - target).abs().argmin())]["strike"])


@dataclass(frozen=True)
class ExitRules:
    profit_take: float | None = 0.5  # close when P&L reaches this share of the credit (or debit)
    stop_loss: float | None = 2.0  # close when the loss reaches this multiple of the credit (or debit)
    exit_dte: int | None = 7  # close when the nearest leg has this many calendar days left

    def check(self, trade: dict[str, Any]) -> str | None:
        basis = abs(trade.get("entry_cash_flow", 0.0))
        if basis == 0:
            return None
        pnl = trade["cash_flow"] + trade["mark_value"]
        if self.profit_take is not None and pnl >= self.profit_take * basis:
            return "profit_take"
        if self.stop_loss is not None and pnl <= -self.stop_loss * basis:
            return "stop_loss"
        if self.exit_dte is not None and trade["days_to_expiry"] <= self.exit_dte:
            return "exit_dte"
        return None


@dataclass
class PutCreditSpread:
    market: MarketInputs
    target_dte: int = 35
    min_dte: int = 25
    max_dte: int = 50
    short_delta: float = 0.25
    width: float = 5.0
    contracts: int = 1
    rules: ExitRules = ExitRules()
    name: str = "put_credit_spread"

    @property
    def params(self) -> dict[str, Any]:
        return {"target_dte": self.target_dte, "short_delta": self.short_delta, "width": self.width,
                "profit_take": self.rules.profit_take, "stop_loss": self.rules.stop_loss,
                "exit_dte": self.rules.exit_dte, "rate_source": self.market.rate_source}

    def entry(self, view: ChainView) -> Strategy | None:
        exp = pick_expiry(view.chain, view.date, self.target_dte, self.min_dte, self.max_dte)
        if exp is None:
            return None
        puts = view.chain[(pd.to_datetime(view.chain["expiry"]).dt.date == exp) & (view.chain["right"] == "P")
                          & (view.chain["bid"] > 0)]
        puts = with_deltas(puts, view.underlying_close, view.date, self.market)
        k_short = _nearest(puts, -self.short_delta)
        if k_short is None or not (puts["strike"] == k_short - self.width).any():
            return None
        return vertical("P", k_short - self.width, k_short, exp, self.contracts)

    def exit(self, view: ChainView, trade: dict[str, Any]) -> str | None:
        return self.rules.check(trade)


@dataclass
class IronCondorStrategy:
    market: MarketInputs
    target_dte: int = 35
    min_dte: int = 25
    max_dte: int = 50
    short_delta: float = 0.20
    width: float = 5.0
    contracts: int = 1
    rules: ExitRules = ExitRules()
    name: str = "iron_condor"

    @property
    def params(self) -> dict[str, Any]:
        return {"target_dte": self.target_dte, "short_delta": self.short_delta, "width": self.width,
                "profit_take": self.rules.profit_take, "stop_loss": self.rules.stop_loss,
                "exit_dte": self.rules.exit_dte, "rate_source": self.market.rate_source}

    def entry(self, view: ChainView) -> Strategy | None:
        exp = pick_expiry(view.chain, view.date, self.target_dte, self.min_dte, self.max_dte)
        if exp is None:
            return None
        sub = view.chain[(pd.to_datetime(view.chain["expiry"]).dt.date == exp) & (view.chain["bid"] > 0)]
        sub = with_deltas(sub, view.underlying_close, view.date, self.market)
        kp = _nearest(sub[sub["right"] == "P"], -self.short_delta)
        kc = _nearest(sub[sub["right"] == "C"], self.short_delta)
        if kp is None or kc is None or kp >= kc:
            return None
        strikes = set(sub["strike"])
        if kp - self.width not in strikes or kc + self.width not in strikes:
            return None
        return iron_condor(kp - self.width, kp, kc, kc + self.width, exp, self.contracts)

    def exit(self, view: ChainView, trade: dict[str, Any]) -> str | None:
        return self.rules.check(trade)
