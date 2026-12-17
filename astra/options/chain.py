"""Analytics on one observed option chain: time to expiry, mid and spread, implied volatility, greeks,
put-call parity checks and liquidity flags. Rates and dividends are explicit inputs, labelled in the output."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from astra.options.iv import implied_vol
from astra.options.pricing import Dividend, bsm_greeks, crr_greeks

NY = "America/New_York"
SECONDS_PER_YEAR = 365.0 * 86400


@dataclass(frozen=True)
class MarketInputs:
    """Inputs that do not come from the option quotes. ``rate_source`` and ``dividend_source`` must say where
    each value came from (for example "Treasury 3M CMT 2024-03-01" or "assumed")."""

    rate: float
    rate_source: str
    dividend_yield: float = 0.0
    dividends: tuple[Dividend, ...] = field(default_factory=tuple)
    dividend_source: str = "none"

    def __post_init__(self) -> None:
        if not self.rate_source.strip():
            raise ValueError("rate_source is required")


@dataclass(frozen=True)
class LiquidityRules:
    max_rel_spread: float = 0.25
    min_bid: float = 0.05
    min_open_interest: int = 10


def time_to_expiry(expiry: pd.Series, quote_time: pd.Series) -> pd.Series:
    """Years from quote time to 16:00 New York on the expiry date (ACT/365)."""
    exp = pd.to_datetime(expiry).dt.tz_localize(None).dt.normalize() + pd.Timedelta(hours=16)
    exp_utc = exp.dt.tz_localize(NY).dt.tz_convert("UTC")
    qt = pd.to_datetime(quote_time, utc=True)
    return (exp_utc - qt).dt.total_seconds() / SECONDS_PER_YEAR


def _dividends_relative(divs: tuple[Dividend, ...], t_exp: float) -> tuple[Dividend, ...]:
    return tuple(d for d in divs if 0 < d.t <= t_exp)


def analyse_chain(chain: pd.DataFrame, market: MarketInputs, *, american: bool = True,
                  rules: LiquidityRules | None = None, steps: int = 150, spread_ivs: bool = True) -> pd.DataFrame:
    """Add analytics columns to a chain from :meth:`PointInTimeStore.option_chain` (or the same columns).

    American contracts use a CRR tree for IV and greeks; European ones use BSM. IV is solved from the mid and
    also from bid and ask so the quoted spread shows up as an IV range.
    """
    rules = rules or LiquidityRules()
    df = chain.copy()
    if "right" not in df and "option_right" in df:
        df["right"] = df["option_right"]
    df["t"] = time_to_expiry(df["expiry"], df["quote_time"])
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    df["rel_spread"] = df["spread"] / df["mid"].where(df["mid"] > 0)
    s = df["underlying_price"].astype(float)
    w = np.where(df["right"] == "C", 1.0, -1.0)
    df["intrinsic"] = np.maximum(w * (s - df["strike"]), 0.0)
    df["log_moneyness"] = np.log(df["strike"] / s)
    flags: list[list[str]] = [[] for _ in range(len(df))]
    cols: dict[str, list[float]] = {c: [] for c in
                                    ("iv", "iv_bid", "iv_ask", "delta", "gamma", "vega", "theta", "rho")}
    reasons: list[str] = []
    for i, row in enumerate(df.to_dict("records")):
        t, k, right = float(row["t"]), float(row["strike"]), row["right"]
        sp = float(row["underlying_price"])
        divs = _dividends_relative(market.dividends, t)
        kw = {"q": market.dividend_yield, "dividends": divs, "american": american, "steps": steps}
        res = implied_vol(float(row["mid"]), sp, k, t, market.rate, right, **kw)  # type: ignore[arg-type]
        cols["iv"].append(res.vol)
        if spread_ivs:
            cols["iv_bid"].append(implied_vol(float(row["bid"]), sp, k, t, market.rate, right, **kw).vol)  # type: ignore[arg-type]
            cols["iv_ask"].append(implied_vol(float(row["ask"]), sp, k, t, market.rate, right, **kw).vol)  # type: ignore[arg-type]
        else:
            cols["iv_bid"].append(np.nan)
            cols["iv_ask"].append(np.nan)
        reasons.append(res.reason)
        if res.ok and (american or divs):
            g = crr_greeks(sp, k, t, market.rate, res.vol, right, **kw)  # type: ignore[arg-type]
            for c in ("delta", "gamma", "vega", "theta", "rho"):
                cols[c].append(g[c])
        elif res.ok:
            ge = bsm_greeks(sp, k, t, market.rate, market.dividend_yield, res.vol, right)
            for c in ("delta", "gamma", "vega", "theta", "rho"):
                cols[c].append(float(ge[c]))
        else:
            for c in ("delta", "gamma", "vega", "theta", "rho"):
                cols[c].append(np.nan)
        if row["bid"] <= 0:
            flags[i].append("zero_bid")
        if row["ask"] < row["bid"]:
            flags[i].append("crossed")
        if row["bid"] < rules.min_bid:
            flags[i].append("low_bid")
        rel = row["rel_spread"]
        if pd.notna(rel) and rel > rules.max_rel_spread:
            flags[i].append("wide_spread")
        oi = row.get("open_interest")
        if oi is not None and pd.notna(oi) and oi < rules.min_open_interest:
            flags[i].append("low_open_interest")
        if row["ask"] < row["intrinsic"] - 1e-9:
            flags[i].append("ask_below_intrinsic")
        if not res.ok:
            flags[i].append("no_iv")
    for c, v in cols.items():
        df[c] = v
    df["iv_reason"] = reasons
    df["flags"] = [",".join(f) for f in flags]
    df["liquid"] = ~df["flags"].str.contains("zero_bid|crossed|wide_spread|low_open_interest|low_bid")
    df["rate"] = market.rate
    df["rate_source"] = market.rate_source
    df["dividend_source"] = market.dividend_source
    df["model"] = "crr_american" if american else "bsm_european"
    return df


def parity_table(analysed: pd.DataFrame, market: MarketInputs) -> pd.DataFrame:
    """Put-call parity per (expiry, strike) with both sides quoted.

    European: C - P = S e^{-qT} - PV(D) - K e^{-rT}. American bounds: S - PV(D) - K <= C - P <= S - K e^{-rT}.
    Violations are judged against executable prices (buy at ask, sell at bid), so a spread alone never counts.
    """
    a = analysed
    calls = a[a["right"] == "C"].set_index(["expiry", "strike"])
    puts = a[a["right"] == "P"].set_index(["expiry", "strike"])
    j = calls.join(puts, lsuffix="_c", rsuffix="_p", how="inner")
    if j.empty:
        return pd.DataFrame()
    t = j["t_c"].to_numpy()
    k = j.index.get_level_values("strike").to_numpy(dtype=float)
    s = j["underlying_price_c"].to_numpy(dtype=float)
    pvd = np.array([sum(d.amount * np.exp(-market.rate * d.t) for d in market.dividends if 0 < d.t <= tt)
                    for tt in t])
    disc_k = k * np.exp(-market.rate * t)
    lower = s - pvd - k
    upper = s - disc_k
    cp_buy = j["ask_c"].to_numpy() - j["bid_p"].to_numpy()  # cost to buy C, sell P
    cp_sell = j["bid_c"].to_numpy() - j["ask_p"].to_numpy()  # proceeds from sell C, buy P
    out = pd.DataFrame({
        "t": t, "c_minus_p_mid": j["mid_c"].to_numpy() - j["mid_p"].to_numpy(),
        "american_lower": lower, "american_upper": upper,
        "european_value": s * np.exp(-market.dividend_yield * t) - pvd - disc_k,
        "implied_forward": k + np.exp(market.rate * t) * (j["mid_c"].to_numpy() - j["mid_p"].to_numpy()),
        "violates_lower": cp_buy < lower - 1e-9, "violates_upper": cp_sell > upper + 1e-9,
        "both_bid": (j["bid_c"].to_numpy() > 0) & (j["bid_p"].to_numpy() > 0),
    }, index=j.index)
    return out
