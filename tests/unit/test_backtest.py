"""Backtester tests on labelled synthetic bars. Expected values are computed by hand in each test."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from astra.backtest import (
    BacktestConfig,
    CostModel,
    HistoryView,
    MarketData,
    cost_sensitivity,
    deflated_sharpe,
    delay_sensitivity,
    parameter_sensitivity,
    performance,
    probabilistic_sharpe,
    run_backtest,
    walk_forward,
)
from astra.backtest.metrics import expected_max_sharpe
from astra.backtest.strategies import BuyAndHold, CrossSectionalMomentum, MovingAverageTrend

SRC = "synthetic:unit-test"
S0 = 25  # first traded session: leaves 20+ sessions of volume history for the participation cap
FREE = CostModel(commission_per_share=0, min_commission=0, half_spread_bps=0, impact_coef=0,
                 max_participation=1e9, borrow_bps_per_year=0)


def bars(n: int = 300, symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"), seed: int = 0,
         drift: dict[str, float] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2020-01-02", periods=n)
    rows = []
    for s in symbols:
        mu = (drift or {}).get(s, 0.0003)
        c = 100 * np.exp(np.cumsum(rng.normal(mu, 0.01, n)))
        o = c * np.exp(rng.normal(0, 0.002, n))
        for d, oo, cc in zip(sessions, o, c, strict=True):
            rows.append({"symbol": s, "session_date": d, "open": oo, "high": max(oo, cc) * 1.002,
                         "low": min(oo, cc) * 0.998, "close": cc, "volume": 1_000_000.0})
    return pd.DataFrame(rows)


def md(b: pd.DataFrame, actions: pd.DataFrame | None = None, delist: pd.DataFrame | None = None) -> MarketData:
    return MarketData.from_frames(b, actions, delist, data_source=SRC)


def test_buy_and_hold_matches_hand_accounting() -> None:
    d = md(bars(symbols=("AAA",)))
    cfg = BacktestConfig(initial_capital=100_000, costs=FREE, rebalance_every=10_000)
    res = run_backtest(BuyAndHold(("AAA",)), d, cfg, start=S0)
    sh = np.trunc(100_000 / d.open[S0 + 1, 0])
    cash = 100_000 - sh * d.open[S0 + 1, 0]
    assert res.positions["AAA"].iloc[-1] == sh
    assert res.equity.iloc[-1] == pytest.approx(cash + sh * d.close[-1, 0], rel=1e-12)
    assert res.equity.iloc[0] == 100_000  # decision after the first close, fill at the next open
    assert res.hypothetical and res.data_source == SRC


def test_costs_follow_the_model() -> None:
    d = md(bars(symbols=("AAA",)))
    cm = CostModel(commission_per_share=0.01, min_commission=1.0, half_spread_bps=5, impact_coef=1.0,
                   max_participation=1.0)
    res = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(costs=cm, rebalance_every=10_000), start=30)
    tr = res.trades.iloc[0]
    j, t = 0, 31
    adv = float(np.mean((d.close * d.volume)[t - 20 : t, j]))
    lr = np.diff(np.log(d.close[:, j]))[t - 21 : t - 1]
    vol = float(np.std(lr, ddof=1))
    notional = tr["shares"] * d.open[t, j]
    bps = 5 + 1.0 * vol * np.sqrt(notional / adv) * 1e4
    assert tr["slippage_bps"] == pytest.approx(bps, rel=1e-9)
    assert tr["fill_price"] == pytest.approx(d.open[t, j] * (1 + bps / 1e4), rel=1e-12)
    assert tr["commission"] == pytest.approx(max(1.0, 0.01 * tr["shares"]))


def test_participation_cap_partially_fills() -> None:
    d = md(bars(symbols=("AAA",)))
    cm = CostModel(max_participation=0.01)  # 1% of ~$100M ADV = ~$1M, capital is $5M
    res = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(initial_capital=5e6, costs=cm), start=30)
    assert "partial_fill_participation_cap" in set(res.events["event"])
    first = res.trades.iloc[0]
    assert first["shares"] < first["requested"]


def test_split_keeps_equity_continuous_and_doubles_shares() -> None:
    b = bars(symbols=("AAA",))
    ex = b["session_date"].iloc[150]
    after = b["session_date"] >= ex
    b.loc[after, ["open", "high", "low", "close"]] /= 2  # vendor prices are unadjusted
    b.loc[after, "volume"] *= 2
    acts = pd.DataFrame([{"symbol": "AAA", "action_type": "split", "ex_date": ex, "ratio": 2.0, "amount": None}])
    d = md(b, acts)
    res = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    pos = res.positions["AAA"]
    assert pos.iloc[150 - S0] == 2 * pos.iloc[149 - S0]
    clean = run_backtest(BuyAndHold(("AAA",)), md(bars(symbols=("AAA",))),
                         BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    np.testing.assert_allclose(res.equity, clean.equity, rtol=1e-12)
    assert "split" in set(res.events["event"])


def test_dividend_credited_on_ex_date_and_adjusted_history_is_point_in_time() -> None:
    b = bars(symbols=("AAA",))
    ex = b["session_date"].iloc[100]
    acts = pd.DataFrame([{"symbol": "AAA", "action_type": "dividend", "ex_date": ex, "ratio": None, "amount": 2.0}])
    d = md(b, acts)
    res = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    sh = res.positions["AAA"].iloc[99 - S0]
    div_ev = res.events[res.events["event"] == "dividend"].iloc[0]
    assert div_ev["value"] == pytest.approx(sh * 2.0)
    # The adjusted view at t=99 must not reflect the dividend that goes ex at t=100.
    v99 = HistoryView(d, 99).adjusted_close()["AAA"].to_numpy()
    np.testing.assert_allclose(v99, d.close[:100, 0])
    v100 = HistoryView(d, 100).adjusted_close()["AAA"].to_numpy()
    f = (d.close[99, 0] - 2.0) / d.close[99, 0]
    np.testing.assert_allclose(v100[:100], d.close[:100, 0] * f)
    assert v100[100] == d.close[100, 0]


def test_delisting_with_and_without_vendor_return() -> None:
    b = bars(symbols=("AAA", "BBB"))
    last = b["session_date"].iloc[200]
    b = b[~((b["symbol"] == "BBB") & (b["session_date"] > last))]
    dl = pd.DataFrame([{"symbol": "BBB", "last_session": last, "delisting_return": -0.3}])
    d = md(b, None, dl)
    res = run_backtest(BuyAndHold(("AAA", "BBB")), d, BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    tr = res.trades[res.trades["reason"] == "delisting"].iloc[0]
    j = d.col("BBB")
    assert tr["ref_price"] == pytest.approx(d.close[200, j] * 0.7)
    assert res.positions["BBB"].iloc[-1] == 0 and not res.warnings
    d2 = md(b, None, dl.assign(delisting_return=np.nan))
    res2 = run_backtest(BuyAndHold(("AAA", "BBB")), d2, BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    assert any("no vendor delisting return" in w for w in res2.warnings)


def test_halted_name_is_not_traded() -> None:
    b = bars(symbols=("AAA", "BBB"))
    fill_day = b["session_date"].iloc[S0 + 1]
    b = b[~((b["symbol"] == "BBB") & (b["session_date"] == fill_day))]
    res = run_backtest(BuyAndHold(("AAA", "BBB")), md(b), BacktestConfig(costs=FREE, rebalance_every=10_000), start=S0)
    assert "unfilled_no_bar" in set(res.events["event"])
    assert res.positions["BBB"].iloc[1] == 0 and res.positions["AAA"].iloc[1] > 0


@dataclass
class Spy:
    """Records what the strategy saw at each decision."""

    name: str = "spy"
    seen: list[tuple[pd.Timestamp, int, float]] = field(default_factory=list)

    @property
    def params(self) -> dict[str, Any]:
        return {}

    def target_weights(self, view: HistoryView) -> pd.Series:
        px = view.adjusted_close()
        self.seen.append((view.date, len(px), float(px.iloc[-1].sum())))
        return pd.Series({"AAA": 0.5})


def test_strategy_never_sees_the_future() -> None:
    b = bars()
    s1 = Spy()
    run_backtest(s1, md(b), BacktestConfig(rebalance_every=5))
    b2 = b.copy()
    late = b2["session_date"] > b2["session_date"].iloc[200]
    b2.loc[late, "close"] *= 3
    s2 = Spy()
    run_backtest(s2, md(b2), BacktestConfig(rebalance_every=5))
    before = [x for x in s1.seen if x[0] <= b["session_date"].iloc[200]]
    assert before == s2.seen[: len(before)]
    assert all(n == i * 5 + 1 for i, (_, n, _) in enumerate(s1.seen))


def test_delay_moves_fills_later_and_shorts_need_permission() -> None:
    d = md(bars(symbols=("AAA",)))
    r1 = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(costs=FREE, rebalance_every=10_000, delay=1), start=S0)
    r3 = run_backtest(BuyAndHold(("AAA",)), d, BacktestConfig(costs=FREE, rebalance_every=10_000, delay=3), start=S0)
    assert r1.trades["date"].iloc[0] == d.sessions[S0 + 1] and r3.trades["date"].iloc[0] == d.sessions[S0 + 3]

    @dataclass
    class Short:
        name: str = "short"

        @property
        def params(self) -> dict[str, Any]:
            return {}

        def target_weights(self, view: HistoryView) -> pd.Series:
            return pd.Series({"AAA": -0.5})

    with pytest.raises(ValueError):
        run_backtest(Short(), d, BacktestConfig(), start=S0)
    rs = run_backtest(Short(), d, BacktestConfig(allow_short=True, rebalance_every=10_000), start=S0)
    assert rs.positions["AAA"].iloc[-1] < 0 and "borrow_cost" in set(rs.events["event"])


def test_metrics_match_hand_calculation() -> None:
    idx = pd.bdate_range("2020-01-01", periods=253)
    r = np.random.default_rng(1).normal(0.0005, 0.01, 252)
    eq = pd.Series(np.r_[100.0, 100 * np.cumprod(1 + r)], index=idx)
    m = performance(eq)
    assert m["total_return"] == pytest.approx(np.prod(1 + r) - 1)
    assert m["cagr"] == pytest.approx(np.prod(1 + r) - 1, rel=1e-9)  # exactly one year
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    peak = np.maximum.accumulate(eq.to_numpy())
    assert m["max_drawdown"] == pytest.approx((eq.to_numpy() / peak - 1).min())
    q = np.quantile(r, 0.05)
    assert m["var_95_daily"] == pytest.approx(-q)
    assert m["expected_shortfall_95_daily"] == pytest.approx(-r[r <= q].mean())


def test_psr_and_deflated_sharpe() -> None:
    r = pd.Series(np.random.default_rng(2).normal(0.001, 0.01, 1000))
    psr = probabilistic_sharpe(r)
    sr = r.mean() / r.std(ddof=1)
    denom = np.sqrt(1 - stats.skew(r) * sr + (stats.kurtosis(r, fisher=False) - 1) / 4 * sr**2)
    assert 0.5 < psr < 1 and psr == pytest.approx(float(stats.norm.cdf(sr * np.sqrt(999) / denom)))
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0
    assert deflated_sharpe(r, 100, 0.002) < psr


def test_momentum_engine_runs_and_reports_costs() -> None:
    drift = {f"S{i}": 0.0002 * (i - 5) for i in range(12)}
    d = md(bars(600, tuple(drift), drift=drift))
    res = run_backtest(CrossSectionalMomentum(lookback=126, skip=5, top_n=3), d, BacktestConfig())
    m = performance(res.equity, res.trades, weights=res.weights)
    assert m["total_costs"] > 0 and m["n_trades"] > 0 and 0 < m["avg_gross_exposure"] <= 1.0
    cs = cost_sensitivity(CrossSectionalMomentum(lookback=126, skip=5, top_n=3), d, BacktestConfig())
    assert cs["cagr"].is_monotonic_decreasing  # more cost, less return
    ds = delay_sensitivity(MovingAverageTrend(20, 60), d, BacktestConfig())
    assert list(ds["delay"]) == [1, 2, 5]


def test_walk_forward_uses_only_past_windows() -> None:
    drift = {f"S{i}": 0.0002 * (i - 4) for i in range(8)}
    d = md(bars(700, tuple(drift), seed=3, drift=drift))
    wf = walk_forward(lambda **p: CrossSectionalMomentum(**p), {"lookback": [60, 120], "skip": [5], "top_n": [2, 4]},
                      d, BacktestConfig(rebalance_every=21), train=250, test=100, first_start=130)
    f = wf.folds
    assert len(f) == 3 and (pd.to_datetime(f["test_start"]) > pd.to_datetime(f["train_end"])).all()
    assert wf.n_trials == 4 and len(wf.trial_sharpes) == 12
    assert len(wf.oos_returns) == 300 and wf.oos_returns.index.is_monotonic_increasing
    assert 0 <= wf.metrics["deflated_sharpe"] <= 1
    ps = parameter_sensitivity(lambda **p: MovingAverageTrend(**p), {"fast": [10, 20], "slow": [50, 100]}, d,
                               BacktestConfig())
    assert len(ps) == 4 and {"sharpe", "turnover_annual"} <= set(ps.columns)
