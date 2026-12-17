"""Example research strategies. They exist to exercise the engine and are not recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from astra.backtest.data import HistoryView


@dataclass
class BuyAndHold:
    symbols: tuple[str, ...]
    name: str = "buy_and_hold"

    @property
    def params(self) -> dict[str, Any]:
        return {"symbols": list(self.symbols)}

    def target_weights(self, view: HistoryView) -> pd.Series:
        names = [s for s in self.symbols if s in view.tradable()]
        return pd.Series(1.0 / len(names), index=names) if names else pd.Series(dtype=float)


@dataclass
class CrossSectionalMomentum:
    lookback: int = 252
    skip: int = 21
    top_n: int = 10
    name: str = "xs_momentum"

    @property
    def params(self) -> dict[str, Any]:
        return {"lookback": self.lookback, "skip": self.skip, "top_n": self.top_n}

    def target_weights(self, view: HistoryView) -> pd.Series:
        px = view.adjusted_close(self.lookback + 1)
        if len(px) <= self.lookback:
            return pd.Series(dtype=float)
        mom = (px.iloc[-1 - self.skip] / px.iloc[0] - 1)[view.tradable()].dropna()
        top = mom.nlargest(self.top_n).index
        return pd.Series(1.0 / len(top), index=top) if len(top) else pd.Series(dtype=float)


@dataclass
class MovingAverageTrend:
    fast: int = 50
    slow: int = 200
    name: str = "ma_trend"

    @property
    def params(self) -> dict[str, Any]:
        return {"fast": self.fast, "slow": self.slow}

    def target_weights(self, view: HistoryView) -> pd.Series:
        px = view.adjusted_close(self.slow)
        if len(px) < self.slow:
            return pd.Series(dtype=float)
        tradable = view.tradable()
        on = [s for s in tradable if px[s].tail(self.fast).mean() > px[s].mean()]
        return pd.Series(1.0 / len(tradable), index=on) if on else pd.Series(dtype=float)
