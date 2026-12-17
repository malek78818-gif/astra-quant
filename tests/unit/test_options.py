"""Options analytics tests. Chains here are synthetic: quotes are generated from a known model and labelled
as such, so the analytics can be checked against the parameters that produced them."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from astra.core.errors import DataIntegrityError
from astra.options import (
    Dividend,
    MarketInputs,
    analyse_chain,
    bsm_greeks,
    bsm_price,
    crr_greeks,
    crr_price,
    implied_vol,
    parity_table,
)
from astra.options.features import chain_features, history_features
from astra.options.strategies import (
    calendar,
    cash_secured_put,
    covered_call,
    iron_condor,
    long_call,
    price_strategy,
    risk_profile,
    straddle,
    vertical,
)
from astra.options.surface import atm_iv, constant_maturity_iv, delta_skew, expected_move, iv_rank_percentile

# ---------------------------------------------------------------- pricing


def test_bsm_matches_textbook_values() -> None:
    # Hull, Options Futures and Other Derivatives, Example 15.6: c = 4.76, p = 0.81.
    assert float(bsm_price(42, 40, 0.5, 0.1, 0.0, 0.2, "C")) == pytest.approx(4.7594, abs=1e-4)
    assert float(bsm_price(42, 40, 0.5, 0.1, 0.0, 0.2, "P")) == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity_and_expiry(q: float) -> None:
    s, k, t, r, v = 100.0, np.array([80.0, 100, 120]), 0.75, 0.04, 0.3
    c, p = bsm_price(s, k, t, r, q, v, "C"), bsm_price(s, k, t, r, q, v, "P")
    np.testing.assert_allclose(c - p, s * np.exp(-q * t) - k * np.exp(-r * t), atol=1e-12)
    np.testing.assert_allclose(bsm_price(s, k, 0.0, r, q, v, "C"), np.maximum(s - k, 0))


@pytest.mark.parametrize("right", ["C", "P"])
def test_bsm_greeks_match_finite_differences(right: str) -> None:
    s, k, t, r, q, v = 105.0, 100.0, 0.4, 0.03, 0.01, 0.25
    g = bsm_greeks(s, k, t, r, q, v, right)  # type: ignore[arg-type]

    def f(**kw: float) -> float:
        a = {"s": s, "t": t, "r": r, "v": v} | kw
        return float(bsm_price(a["s"], k, a["t"], a["r"], q, a["v"], right))  # type: ignore[arg-type]

    h = 1e-4
    assert float(g["delta"]) == pytest.approx((f(s=s + h) - f(s=s - h)) / (2 * h), rel=1e-6)
    assert float(g["gamma"]) == pytest.approx((f(s=s + 1e-2) - 2 * f() + f(s=s - 1e-2)) / 1e-4, rel=1e-4)
    assert float(g["vega"]) == pytest.approx((f(v=v + h) - f(v=v - h)) / (2 * h), rel=1e-6)
    assert float(g["theta"]) == pytest.approx(-(f(t=t + h) - f(t=t - h)) / (2 * h), rel=1e-5)
    assert float(g["rho"]) == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), rel=1e-6)


@pytest.mark.parametrize(("s", "ref"), [(36, 4.4867), (40, 2.3196), (44, 1.1135)])
def test_american_put_matches_published_benchmarks(s: float, ref: float) -> None:
    # K=40, r=6%, vol=20%, T=1: accurate American put values used throughout the literature.
    assert crr_price(s, 40, 1.0, 0.06, 0.2, "P", steps=2000) == pytest.approx(ref, abs=2e-3)


def test_tree_converges_to_bsm_for_european_and_calls_without_dividends() -> None:
    e = crr_price(100, 95, 0.5, 0.05, 0.3, "P", q=0.02, american=False, steps=2000)
    assert e == pytest.approx(float(bsm_price(100, 95, 0.5, 0.05, 0.02, 0.3, "P")), abs=5e-3)
    am_call = crr_price(100, 95, 0.5, 0.05, 0.3, "C", american=True, steps=2000)
    assert am_call == pytest.approx(float(bsm_price(100, 95, 0.5, 0.05, 0.0, 0.3, "C")), abs=5e-3)


def test_discrete_dividend_creates_early_exercise_premium_for_calls() -> None:
    div = (Dividend(0.25, 3.0),)
    am = crr_price(100, 90, 0.5, 0.03, 0.2, "C", dividends=div, american=True)
    eu = crr_price(100, 90, 0.5, 0.03, 0.2, "C", dividends=div, american=False)
    assert am > eu + 0.1  # deep ITM call just before a large dividend: exercise is worth something
    s_star = 100 - 3.0 * np.exp(-0.03 * 0.25)
    assert eu == pytest.approx(float(bsm_price(s_star, 90, 0.5, 0.03, 0.0, 0.2, "C")), abs=0.01)


def test_tree_greeks_close_to_bsm_for_european() -> None:
    g = crr_greeks(100, 100, 0.5, 0.03, 0.25, "C", american=False, steps=800)
    a = bsm_greeks(100, 100, 0.5, 0.03, 0.0, 0.25, "C")
    assert g["delta"] == pytest.approx(float(a["delta"]), abs=5e-3)
    assert g["vega"] == pytest.approx(float(a["vega"]), rel=0.02)
    assert g["theta"] == pytest.approx(float(a["theta"]), rel=0.05)


# ---------------------------------------------------------------- implied vol


@pytest.mark.parametrize("american", [False, True])
def test_implied_vol_round_trip(american: bool) -> None:
    for right in ("C", "P"):
        for k in (80.0, 100.0, 125.0):
            px = crr_price(100, k, 0.3, 0.04, 0.35, right, american=american, steps=2000) if american else float(
                bsm_price(100, k, 0.3, 0.04, 0.0, 0.35, right))  # type: ignore[arg-type]
            res = implied_vol(px, 100, k, 0.3, 0.04, right, american=american, steps=200)  # type: ignore[arg-type]
            # Prices from a 2000-step tree, solved on a 200-step tree (or exact BSM for calls): small gap.
            assert res.ok and res.vol == pytest.approx(0.35, abs=1e-5 if not american else 1e-3)


def test_implied_vol_refuses_impossible_prices() -> None:
    assert not implied_vol(5.0, 100, 80, 0.5, 0.0, "C").ok  # below intrinsic
    assert "below" in implied_vol(5.0, 100, 80, 0.5, 0.0, "C").reason
    assert not implied_vol(150.0, 100, 80, 0.5, 0.0, "C").ok  # above the stock price
    assert not implied_vol(0.0, 100, 80, 0.5, 0.0, "C").ok
    assert implied_vol(1.0, 100, 80, 0.0, 0.0, "C").reason == "expired"


# ---------------------------------------------------------------- chains

QT = pd.Timestamp("2024-03-01 20:45", tz="UTC")  # 15:45 New York
EXPIRIES = [date(2024, 3, 22), date(2024, 4, 19), date(2024, 5, 17)]
S0, R = 500.0, 0.05


def smile_vol(k: float, t: float) -> float:
    lm = np.log(k / S0)
    return 0.20 + 0.02 * np.sqrt(0.25 / t) * 0 - 0.15 * lm + 0.4 * lm**2 + 0.03 * t


def synthetic_chain(half_spread: float = 0.02) -> pd.DataFrame:
    rows = []
    for exp in EXPIRIES:
        t = ((pd.Timestamp(exp).tz_localize("America/New_York") + pd.Timedelta(hours=16)) - QT).total_seconds() / (
            365 * 86400)
        for k in np.arange(400, 605, 5.0):
            for right in ("C", "P"):
                px = float(bsm_price(S0, k, t, R, 0.0, smile_vol(k, t), right))  # type: ignore[arg-type]
                rows.append({"contract": f"SYN{exp}{right}{k}", "underlying": "SYN", "quote_time": QT,
                             "right": right, "strike": k, "expiry": exp, "bid": max(px - half_spread, 0.0),
                             "ask": px + half_spread, "underlying_price": S0, "volume": 10 if right == "C" else 15,
                             "open_interest": 100 if right == "C" else 300})
    return pd.DataFrame(rows)


MARKET = MarketInputs(rate=R, rate_source="synthetic test constant")


@pytest.fixture(scope="module")
def analysed() -> pd.DataFrame:
    return analyse_chain(synthetic_chain(), MARKET, american=False)


def test_analyse_chain_recovers_iv_and_greeks(analysed: pd.DataFrame) -> None:
    ok = analysed[analysed["iv"].notna() & (analysed["mid"] > 0.5)]
    true = [smile_vol(k, t) for k, t in zip(ok["strike"], ok["t"], strict=True)]
    np.testing.assert_allclose(ok["iv"], true, atol=2e-3)
    both = ok[ok["iv_bid"].notna()]
    assert (both["iv_bid"] <= both["iv"] + 1e-12).all() and (ok["iv_ask"] >= ok["iv"] - 1e-12).all()
    assert ok["iv_bid"].isna().any()  # deep in-the-money bids below the lower bound get no IV, not a guess
    calls = ok[ok["right"] == "C"]
    assert ((calls["delta"] > 0) & (calls["delta"] < 1)).all()
    assert set(analysed["rate_source"]) == {"synthetic test constant"}


def test_time_to_expiry_uses_ny_close(analysed: pd.DataFrame) -> None:
    t0 = analysed[analysed["expiry"] == EXPIRIES[0]]["t"].iloc[0]
    # 15:45 EST on Mar 1 to 16:00 EDT on Mar 22 (DST began Mar 10): 21 days less 45 minutes.
    assert t0 * 365 == pytest.approx(21 - 45 / 1440, abs=1e-9)


def test_liquidity_flags() -> None:
    ch = synthetic_chain().head(4).copy()
    ch.loc[0, ["bid", "ask"]] = [0.0, 0.1]
    ch.loc[1, ["bid", "ask"]] = [2.0, 1.0]
    ch.loc[2, "open_interest"] = 1
    a = analyse_chain(ch, MARKET, american=False)
    assert "zero_bid" in a.loc[0, "flags"] and "crossed" in a.loc[1, "flags"]
    assert "low_open_interest" in a.loc[2, "flags"] and not a.loc[:2, "liquid"].any()


def test_parity_holds_on_consistent_chain_and_flags_violation(analysed: pd.DataFrame) -> None:
    pt = parity_table(analysed, MARKET)
    pt = pt[pt["both_bid"]]  # a floored zero bid moves the mid away from the model value
    np.testing.assert_allclose(pt["c_minus_p_mid"], pt["european_value"], atol=1e-6)
    np.testing.assert_allclose(pt["implied_forward"], S0 * np.exp(R * pt["t"]), rtol=1e-6)
    assert not pt["violates_lower"].any() and not pt["violates_upper"].any()
    bad = synthetic_chain()
    i = bad.index[(bad["right"] == "C") & (bad["strike"] == 450) & (bad["expiry"] == EXPIRIES[0])][0]
    bad.loc[i, ["bid", "ask"]] = [70.0, 70.1]  # call far above the upper bound S - K e^{-rT}
    pt2 = parity_table(analyse_chain(bad, MARKET, american=False), MARKET)
    assert pt2["violates_upper"].sum() == 1


def test_american_chain_on_puts() -> None:
    ch = synthetic_chain()
    ch = ch[(ch["expiry"] == EXPIRIES[1]) & ch["strike"].isin([450.0, 500.0, 550.0])].copy()
    # Replace European put quotes with American tree values at a flat 25% vol.
    t = analyse_chain(ch, MARKET, american=False)["t"].to_numpy()
    for idx, tt in zip(ch.index, t, strict=True):
        if ch.loc[idx, "right"] == "P":
            px = crr_price(S0, ch.loc[idx, "strike"], tt, R, 0.25, "P", steps=150)
            ch.loc[idx, ["bid", "ask"]] = [px - 0.01, px + 0.01]
    a = analyse_chain(ch, MARKET, american=True)
    np.testing.assert_allclose(a.loc[a["right"] == "P", "iv"], 0.25, atol=1e-3)


# ---------------------------------------------------------------- surface


def test_surface_summaries(analysed: pd.DataFrame) -> None:
    term = atm_iv(analysed)
    assert len(term) == 3
    for _, row in term.iterrows():
        assert row["atm_iv"] == pytest.approx(smile_vol(S0, row["t"]), abs=2e-3)
    iv30 = constant_maturity_iv(term, 30)
    t30 = 30 / 365
    w = (t30 - term["t"][0]) / (term["t"][1] - term["t"][0])
    tv = (1 - w) * term["atm_iv"][0] ** 2 * term["t"][0] + w * term["atm_iv"][1] ** 2 * term["t"][1]
    assert iv30 == pytest.approx(np.sqrt(tv / t30), rel=1e-9)
    assert np.isnan(constant_maturity_iv(term, 5)) and np.isnan(constant_maturity_iv(term, 200))
    sk = delta_skew(analysed, EXPIRIES[1])
    assert sk["put_iv"] > sk["call_iv"]  # planted negative skew
    em = expected_move(analysed, EXPIRIES[0])
    assert em["straddle"] == pytest.approx(em["one_sd"] * 0.8, rel=0.05)  # straddle ~ 0.8 sd for ATM


def test_iv_rank_and_percentile_are_trailing() -> None:
    h = pd.Series(np.r_[np.linspace(0.1, 0.3, 300), [0.2]], index=pd.bdate_range("2020-01-01", periods=301))
    rp = iv_rank_percentile(h, 252)
    assert rp["iv_rank"].iloc[:251].isna().all()
    last = rp.iloc[-1]
    window = h.iloc[-252:]
    assert last["iv_rank"] == pytest.approx((0.2 - window.min()) / (window.max() - window.min()))
    assert last["iv_percentile"] == pytest.approx(float((window.iloc[:-1] < 0.2).mean()))
    h2 = h.copy()
    h2.iloc[-1] = 9.0
    np.testing.assert_allclose(iv_rank_percentile(h2, 252).iloc[:-1].fillna(-1), rp.iloc[:-1].fillna(-1))


def test_chain_features(analysed: pd.DataFrame) -> None:
    f = chain_features(analysed)
    assert f["atm_iv_30d"] == pytest.approx(constant_maturity_iv(atm_iv(analysed), 30))
    assert f["skew_25d"] > 0
    assert f["put_call_volume"] == pytest.approx(1.5) and f["put_call_open_interest"] == pytest.approx(3.0)
    daily = pd.DataFrame({"atm_iv_30d": np.linspace(0.2, 0.3, 260)}, index=pd.bdate_range("2023-01-02", periods=260))
    hf = history_features(daily, pd.Series(0.18, index=daily.index))
    assert hf["iv_minus_rv21"].iloc[-1] == pytest.approx(0.12)
    assert hf["iv_rank_252"].iloc[-1] == pytest.approx(1.0)


# ---------------------------------------------------------------- strategies


def test_iron_condor_profile(analysed: pd.DataFrame) -> None:
    ic = iron_condor(450, 470, 530, 550, EXPIRIES[0])
    p = price_strategy(ic, analysed)
    assert p.entry_cost < 0  # credit
    assert p.entry_cost > p.entry_cost_mid  # executable credit is smaller than mid credit
    prof = risk_profile(p, vol_for_pop=0.2, years_to_at=21 / 365, rate=R)
    credit = -p.entry_cost
    assert prof["max_profit"] == pytest.approx(credit, abs=1e-6)
    assert prof["max_loss"] == pytest.approx(-(20 * 100 - credit), abs=1e-6)
    lo, hi = prof["breakevens"]  # type: ignore[misc]
    assert lo == pytest.approx(470 - credit / 100, abs=0.05) and hi == pytest.approx(530 + credit / 100, abs=0.05)
    assert 0 < prof["prob_profit_model"] < 1  # type: ignore[operator]
    assert prof["capital_required"] == pytest.approx(20 * 100 - credit, abs=1e-6)


def test_vertical_covered_call_csp_and_unbounded(analysed: pd.DataFrame) -> None:
    bull = vertical("C", 490, 510, EXPIRIES[0])
    assert bull.name == "bull call vertical"
    pb = risk_profile(price_strategy(bull, analysed))
    assert pb["max_profit"] == pytest.approx(2000 + pb["max_loss"], abs=1e-6)  # type: ignore[operator]
    lc = risk_profile(price_strategy(long_call(500, EXPIRIES[0]), analysed))
    assert lc["max_profit"] == float("inf")
    csp = price_strategy(cash_secured_put(480, EXPIRIES[0]), analysed)
    assert risk_profile(csp)["capital_required"] == pytest.approx(48000 + csp.entry_cost)
    cc = price_strategy(covered_call(520, EXPIRIES[0]), analysed)
    assert cc.greeks["delta"] < 100 and any("Stock leg" in w for w in cc.warnings)
    st = risk_profile(price_strategy(straddle(500, EXPIRIES[0]), analysed))
    assert len(st["breakevens"]) == 2  # type: ignore[arg-type]


def test_calendar_needs_model_vol_and_values_back_leg(analysed: pd.DataFrame) -> None:
    cal = calendar("C", 500, EXPIRIES[0], EXPIRIES[1])
    p = price_strategy(cal, analysed)
    assert p.entry_cost > 0
    with pytest.raises(ValueError):
        risk_profile(p)
    back = cal.legs[1]
    prof = risk_profile(p, leg_vols={back: 0.22}, rate=R)
    assert prof["max_profit"] > 0 and np.isfinite(prof["max_loss"])  # type: ignore[arg-type,operator]


def test_strategy_refuses_missing_or_illiquid_quotes(analysed: pd.DataFrame) -> None:
    with pytest.raises(DataIntegrityError):
        price_strategy(long_call(503, EXPIRIES[0]), analysed)
    a = analysed.copy()
    a.loc[(a["strike"] == 500) & (a["right"] == "C"), "liquid"] = False
    with pytest.raises(DataIntegrityError):
        price_strategy(long_call(500, EXPIRIES[0]), a)
    assert price_strategy(long_call(500, EXPIRIES[0]), a, allow_illiquid=True).warnings
