"""Chain backtest tests. Chains are synthetic (BSM quotes on a scripted underlying path) and labelled."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from astra.backtest.option_strategies import ExitRules, IronCondorStrategy, PutCreditSpread
from astra.backtest.options_engine import (
    ChainView,
    OptionBacktestConfig,
    OptionCosts,
    UnderlyingData,
    run_options_backtest,
)
from astra.core.errors import DataIntegrityError
from astra.options import MarketInputs, bsm_price
from astra.options.strategies import Strategy, iron_condor, long_call

SRC = "synthetic:unit-test"
R, VOL, HALF = 0.03, 0.25, 0.05


def make_chains(path: np.ndarray, start: str = "2024-01-02", expiries: tuple[date, ...] = (date(2024, 2, 16),),
                strikes: np.ndarray | None = None, vol: float = VOL) -> tuple[pd.DataFrame, pd.DataFrame]:
    sessions = pd.bdate_range(start, periods=len(path))
    strikes = np.arange(80.0, 125.0, 5.0) if strikes is None else strikes
    rows = []
    for d, s in zip(sessions, path, strict=True):
        for exp in expiries:
            t = (pd.Timestamp(exp) - d).days / 365.0
            if t < 0:
                continue
            for k in strikes:
                for right in ("C", "P"):
                    px = float(bsm_price(s, k, t, R, 0.0, vol, right))  # type: ignore[arg-type]
                    rows.append({"quote_date": d, "right": right, "strike": k, "expiry": exp,
                                 "bid": max(round(px - HALF, 2), 0.0), "ask": round(px + HALF, 2),
                                 "origin": "observed"})
    bars = pd.DataFrame({"open": path, "close": path}, index=sessions)
    return pd.DataFrame(rows), bars


@dataclass
class Scripted:
    """Opens one given strategy on the first decision and never exits."""

    strat: Strategy
    name: str = "scripted"
    done: list[bool] = field(default_factory=list)

    @property
    def params(self) -> dict[str, Any]:
        return {}

    def entry(self, view: ChainView) -> Strategy | None:
        if self.done:
            return None
        self.done.append(True)
        return self.strat

    def exit(self, view: ChainView, trade: dict[str, Any]) -> str | None:
        return None


COSTS = OptionCosts(commission_per_contract=0.65, stock_slippage_bps=0.0, stock_commission_per_share=0.0)


def test_refuses_non_observed_quotes() -> None:
    ch, bars = make_chains(np.full(5, 100.0))
    ch.loc[0, "origin"] = "interpolated"
    with pytest.raises(DataIntegrityError):
        run_options_backtest(Scripted(long_call(100, date(2024, 2, 16))), ch, UnderlyingData(bars), data_source=SRC)


@pytest.mark.parametrize("settlement", ["cash", "physical"])
def test_long_call_to_expiry_matches_hand_calculation(settlement: str) -> None:
    exp = date(2024, 1, 19)
    path = np.linspace(100, 110, 14)  # Jan 2 .. Jan 19 (14 sessions), then the next open for stock sale
    path = np.r_[path, 111.0]
    ch, bars = make_chains(path, expiries=(exp,))
    cfg = OptionBacktestConfig(costs=COSTS, settlement=settlement)  # type: ignore[arg-type]
    res = run_options_backtest(Scripted(long_call(100, exp)), ch, UnderlyingData(bars), cfg, data_source=SRC)
    fill = res.fills.iloc[0]
    day1 = ch[(ch["quote_date"] == bars.index[1]) & (ch["right"] == "C") & (ch["strike"] == 100)].iloc[0]
    assert fill["date"] == bars.index[1] and fill["price"] == day1["ask"]  # next session, at the ask
    intrinsic = 110 - 100
    sale = 111.0 if settlement == "physical" else 110.0  # stock sold at the next open
    expected = -day1["ask"] * 100 - 0.65 + (sale - 100) * 100 if settlement == "physical" else (
        -day1["ask"] * 100 - 0.65 + intrinsic * 100)
    assert res.trades["pnl"].iloc[0] == pytest.approx(expected, abs=1e-9)
    assert res.equity.iloc[-1] == pytest.approx(100_000 + expected, abs=1e-9)
    assert res.hypothetical


def test_missing_quote_delays_then_cancels() -> None:
    ch, bars = make_chains(np.full(10, 100.0))
    k = (ch["right"] == "C") & (ch["strike"] == 100)
    ch = ch[~(k & ch["quote_date"].isin(bars.index[1:3]))]  # unquoted on sessions 1 and 2
    res = run_options_backtest(Scripted(long_call(100, date(2024, 2, 16))), ch, UnderlyingData(bars),
                               OptionBacktestConfig(max_fill_lag=3), data_source=SRC)
    assert res.fills["date"].iloc[0] == bars.index[3]
    ch2 = ch[~(k & (ch["quote_date"] >= bars.index[1]))]
    res2 = run_options_backtest(Scripted(long_call(100, date(2024, 2, 16))), ch2, UnderlyingData(bars),
                                OptionBacktestConfig(max_fill_lag=3), data_source=SRC)
    assert res2.fills.empty and "open_order_cancelled_missing_quotes" in set(res2.events["event"])


def test_short_call_assigned_before_dividend_and_pays_it() -> None:
    exp = date(2024, 2, 16)
    path = np.full(12, 120.0)
    ch, bars = make_chains(path, expiries=(exp,), vol=0.10)
    ex = bars.index[6]
    short_call = Strategy("short call", (long_call(90, exp).legs[0].__class__("option", -1, "C", 90.0, exp),))
    res = run_options_backtest(Scripted(short_call), ch, UnderlyingData(bars, dividends=pd.Series({ex: 2.0})),
                               OptionBacktestConfig(costs=COSTS), data_source=SRC)
    ev = res.events
    assigned = ev[ev["event"] == "early_assignment_before_dividend"]
    assert len(assigned) == 1 and assigned["date"].iloc[0] == bars.index[5]
    div = ev[ev["event"] == "dividend_on_settlement_stock"]
    assert div["amount"].iloc[0] == pytest.approx(-200.0)  # short 100 shares owe the $2 dividend
    tr = res.trades.iloc[0]
    fill = res.fills.iloc[0]
    expected = fill["price"] * 100 - 0.65 + 90 * 100 - 200 - 120 * 100
    assert tr["pnl"] == pytest.approx(expected, abs=1e-6)


def test_positions_closed_before_split() -> None:
    ch, bars = make_chains(np.full(12, 100.0))
    split_day = bars.index[6]
    res = run_options_backtest(Scripted(long_call(100, date(2024, 2, 16))), ch,
                               UnderlyingData(bars, splits=pd.Series({split_day: 2.0})), data_source=SRC)
    assert res.trades["exit_reason"].iloc[0] == "pre_split"
    assert res.trades["exit_date"].iloc[0] == split_day and res.warnings


def test_otm_expires_worthless_and_condor_profile() -> None:
    exp = date(2024, 1, 19)
    ch, bars = make_chains(np.full(15, 100.0), expiries=(exp,))
    res = run_options_backtest(Scripted(iron_condor(90, 95, 105, 110, exp)), ch, UnderlyingData(bars),
                               OptionBacktestConfig(costs=COSTS), data_source=SRC)
    assert (res.events["event"] == "expired_worthless").sum() == 4
    credit = res.trades["entry_cash_flow"].iloc[0]
    assert credit > 0 and res.trades["pnl"].iloc[0] == pytest.approx(credit)


def test_rule_strategies_run_on_a_year_of_chains() -> None:
    rng = np.random.default_rng(5)
    n = 250
    path = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n)))
    exps = tuple(d.date() for d in pd.date_range("2024-01-19", periods=14, freq="WOM-3FRI"))
    ch, bars = make_chains(path, expiries=exps, strikes=np.arange(50.0, 160.0, 2.5))
    market = MarketInputs(rate=R, rate_source="synthetic test constant")
    for strat in (PutCreditSpread(market), IronCondorStrategy(market, rules=ExitRules(0.5, 2.0, 5))):
        res = run_options_backtest(strat, ch, UnderlyingData(bars), data_source=SRC, entry_every=5)
        assert len(res.trades) >= 3
        assert set(res.trades["exit_reason"].dropna()) <= {"profit_take", "stop_loss", "exit_dte"}
        assert (res.liquidation_equity <= res.equity + 1e-9).all()
        assert (res.trades["costs"] > 0).all()
