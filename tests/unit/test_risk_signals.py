"""Risk and signal tests on labelled synthetic data, checked against closed forms where they exist."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from astra.options import bsm_price
from astra.risk import (
    HistoricalScenario,
    OptionPosition,
    RiskLimits,
    Shock,
    aggregate_greeks,
    bootstrap_portfolio,
    check_limits,
    christoffersen_independence,
    concentration,
    filtered_historical_var,
    historical_stress,
    historical_var,
    hypothetical_stress,
    kupiec_pof,
    normal_portfolio,
    parametric_var,
    rolling_var_backtest,
    sector_exposure,
)
from astra.signals import SignalEngine, SignalPolicy, fit_weights

IDX = pd.bdate_range("2015-01-01", periods=3000)


def normal_returns(sd: float = 0.01, seed: int = 0, n: int = 3000) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0, sd, n), index=IDX[:n])


def test_var_methods_agree_with_normal_closed_form() -> None:
    r = normal_returns(n=3000)
    z = stats.norm.ppf(0.01)
    analytic_var = -z * 0.01
    analytic_es = 0.01 * stats.norm.pdf(z) / 0.01
    hv, hes = historical_var(r)
    pv, pes = parametric_var(r)
    cv, _ = parametric_var(r, cornish_fisher=True)
    assert hv == pytest.approx(analytic_var, rel=0.08) and hes == pytest.approx(analytic_es, rel=0.08)
    assert pv == pytest.approx(analytic_var, rel=0.03) and pes == pytest.approx(analytic_es, rel=0.03)
    assert cv == pytest.approx(pv, rel=0.05)  # Cornish-Fisher ~ normal when skew and kurtosis ~ 0
    fat = pd.Series(stats.t.rvs(3, size=3000, random_state=1) * 0.01, index=IDX)
    assert parametric_var(fat, cornish_fisher=True)[0] > parametric_var(fat)[0]


def test_filtered_historical_var_tracks_current_volatility() -> None:
    rng = np.random.default_rng(2)
    calm, wild = rng.normal(0, 0.005, 1500), rng.normal(0, 0.03, 60)
    r = pd.Series(np.r_[calm, wild], index=IDX[:1560])
    fv, _, sigma = filtered_historical_var(r)
    hv, _ = historical_var(r)
    assert sigma > 0.015 and fv > 2 * hv


def test_kupiec_and_christoffersen() -> None:
    lr, p = kupiec_pof(10, 1000, 0.99)
    assert lr == pytest.approx(0.0, abs=1e-9) and p == pytest.approx(1.0)
    lr2, p2 = kupiec_pof(25, 1000, 0.99)
    x, n, q = 25, 1000, 0.01
    expected = -2 * ((n - x) * np.log(1 - q) + x * np.log(q) - (n - x) * np.log(1 - x / n) - x * np.log(x / n))
    assert lr2 == pytest.approx(expected) and p2 < 0.001
    clustered = np.zeros(1000)
    clustered[100:110] = 1
    assert christoffersen_independence(clustered)[1] < 0.001
    spread = np.zeros(1000)
    spread[::100] = 1
    assert christoffersen_independence(spread)[1] > 0.05
    bt = rolling_var_backtest(normal_returns(n=1500), window=500)
    _, pk = kupiec_pof(int(bt["hit"].sum()), len(bt), 0.99)
    assert pk > 0.01


def test_monte_carlo_matches_analytic_for_independent_normals() -> None:
    rng = np.random.default_rng(3)
    rets = pd.DataFrame(rng.normal(0, 0.01, (3000, 2)), index=IDX, columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    sd_h = np.sqrt(0.5) * 0.01 * np.sqrt(21)
    analytic = -stats.norm.ppf(0.01) * sd_h
    for sim in (normal_portfolio(rets, w, n_paths=20000), bootstrap_portfolio(rets, w, n_paths=20000)):
        assert sim.var[0.99] == pytest.approx(analytic, rel=0.1)
        assert sim.label == "simulated" and sim.es[0.99] > sim.var[0.99]


def test_historical_stress_never_fills_missing_with_zero() -> None:
    closes = pd.DataFrame({"A": np.linspace(100, 80, 30), "SPY": np.linspace(100, 90, 30), "B": np.nan},
                          index=pd.bdate_range("2020-02-19", periods=30))
    sc = (HistoricalScenario("test", "2020-02-19", str(closes.index[-1].date())),)
    pos = pd.Series({"A": 10_000.0, "B": 5_000.0})
    out = historical_stress(pos, closes, sc)
    assert out["pnl"].iloc[0] == pytest.approx(-2000.0) and out["missing"].iloc[0] == ["B"]
    out2 = historical_stress(pos, closes, sc, benchmark="SPY", betas=pd.Series({"B": 1.5}))
    assert out2["pnl"].iloc[0] == pytest.approx(-2000.0 + 5000 * 1.5 * -0.1)
    assert out2["proxied"].iloc[0] == ["B"]


def test_hypothetical_stress_full_revaluation() -> None:
    opt = OptionPosition("A", "P", 95.0, 0.25, 0.2, contracts=-2)
    out = hypothetical_stress(pd.Series({"A": 10_000.0}), [opt], pd.Series({"A": 100.0}),
                              [Shock("down", {"*": -0.1}, 0.1)])
    v0 = float(bsm_price(100, 95, 0.25, 0, 0, 0.2, "P"))
    v1 = float(bsm_price(90, 95, 0.25, 0, 0, 0.3, "P"))
    assert out["option_pnl"].iloc[0] == pytest.approx((v1 - v0) * -2 * 100)
    assert out["stock_pnl"].iloc[0] == pytest.approx(-1000.0)


def test_exposures_and_limits() -> None:
    w = pd.Series({"A": 0.4, "B": 0.3, "C": -0.3})
    c = concentration(w)
    assert c["gross"] == pytest.approx(1.0) and c["net"] == pytest.approx(0.4)
    assert c["hhi"] == pytest.approx(0.16 + 0.09 + 0.09) and c["effective_n"] == pytest.approx(1 / 0.34)
    se = sector_exposure(w, pd.Series({"A": "Tech", "B": "Tech"}))
    assert se.loc["Tech", "gross"] == pytest.approx(0.7) and se.loc["Unclassified", "net"] == pytest.approx(-0.3)
    lim = check_limits(w, RiskLimits(), sectors=pd.Series({"A": "Tech", "B": "Tech"}), var_99=0.01)
    assert set(lim.loc[~lim["ok"], "check"]) == {"largest_position", "effective_n", "max_sector_gross"}
    legs = pd.DataFrame({"underlying": ["A", "A"], "contracts": [1, -2], "multiplier": [100, 100],
                         "delta": [0.5, 0.3], "gamma": [0.02, 0.01], "vega": [20.0, 15.0], "theta": [-10.0, -8.0]})
    g = aggregate_greeks(legs, pd.Series({"A": 100.0}))
    assert g.loc["A", "delta_dollars"] == pytest.approx((0.5 - 0.6) * 100 * 100)
    assert g.loc["A", "vega_per_point"] == pytest.approx((20 - 30) * 100 / 100)
    assert g.loc["A", "theta_per_day"] == pytest.approx((-10 + 16) * 100 / 365)
    assert g.loc["A", "gamma_dollars_1pct"] == pytest.approx((0.02 - 0.02) * 100 * 1.0 * 100)


# ------------------------------------------------------------------ signals


def history(n_dates: int = 600, informative: float = 1.5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    rows = []
    for d in dates:
        for s in range(20):
            z = rng.normal()
            p_true = 1 / (1 + np.exp(-informative * z))
            y = float(rng.random() < p_true)
            ret = (0.02 if y else -0.02) + rng.normal(0, 0.005)
            rows.append({"symbol": f"S{s}", "session_date": d, "label_end": d + pd.tseries.offsets.BDay(5),
                         "good": p_true, "noise": float(np.clip(0.5 + rng.normal(0, 0.1), 0.01, 0.99)),
                         "y": y, "fwd_ret": ret, "regime": "calm" if d.month % 2 else "turbulent"})
    return pd.DataFrame(rows)


def test_signal_emitted_with_oos_weights_and_distribution() -> None:
    h = history()
    eng = SignalEngine(h, ["good", "noise"], SignalPolicy(min_agreement=0.5))
    sig = eng.signal("S1", h["session_date"].max(), {"good": 0.85, "noise": 0.55}, regime="calm")
    assert sig.direction == "BULLISH", sig.reasons
    assert sig.weights["good"] > 0.8 and sig.oos_p_value is not None and sig.oos_p_value < 0.01
    assert sig.return_quantiles["q50"] > 0 and sig.hit_rate_ci is not None and sig.hit_rate_ci[0] > 0.5
    bear = eng.signal("S1", h["session_date"].max(), {"good": 0.12, "noise": 0.45})
    assert bear.direction == "BEARISH"


def test_no_signal_reasons() -> None:
    h = history(informative=0.0, seed=1)
    eng = SignalEngine(h, ["good", "noise"])
    s = eng.signal("S1", h["session_date"].max(), {"good": 0.8, "noise": 0.8})
    assert s.direction == "NO_SIGNAL" and any("base rate" in r for r in s.reasons)
    h2 = history()
    eng2 = SignalEngine(h2, ["good", "noise"])
    assert any("edge too small" in r for r in eng2.signal("S1", h2["session_date"].max(),
                                                          {"good": 0.51, "noise": 0.5}).reasons)
    short = SignalEngine(h2[h2["session_date"] < h2["session_date"].iloc[0] + pd.Timedelta(days=100)],
                         ["good", "noise"])
    assert "insufficient" in short.signal("S1", h2["session_date"].max(), {"good": 0.9, "noise": 0.5}).reasons[0]
    assert "missing" in eng2.signal("S1", h2["session_date"].max(), {"good": 0.9}).reasons[0]
    strict = SignalEngine(h2, ["good", "noise"], SignalPolicy(round_trip_cost=0.05))
    assert any("does not cover costs" in r for r in strict.signal("S1", h2["session_date"].max(),
                                                                  {"good": 0.9, "noise": 0.6}).reasons)


def test_signal_uses_only_outcomes_known_at_the_time() -> None:
    h = history()
    t = h["session_date"].iloc[len(h) // 2]
    eng = SignalEngine(h, ["good", "noise"])
    a = eng.signal("S1", t, {"good": 0.8, "noise": 0.6})
    h2 = h.copy()
    h2.loc[h2["label_end"] >= t, ["y", "fwd_ret"]] = [0.0, -0.5]  # rewrite outcomes not yet known at t
    b = SignalEngine(h2, ["good", "noise"]).signal("S1", t, {"good": 0.8, "noise": 0.6})
    assert a.weights == b.weights and a.return_quantiles == b.return_quantiles and a.direction == b.direction


def test_fit_weights_prefers_informative_source() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0.1, 0.9, 5000)
    y = (rng.random(5000) < p).astype(float)
    w = fit_weights(np.column_stack([p, np.full(5000, 0.5), rng.uniform(0.1, 0.9, 5000)]), y)
    assert w[0] > 0.8 and w.sum() == pytest.approx(1.0)
