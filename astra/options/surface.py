"""Volatility surface summaries from an analysed chain: smiles, ATM term structure, constant-maturity IV, skew,
expected move and put/call ratios. Interpolated values are derived, never presented as quotes, and nothing is
extrapolated beyond the quoted strikes or expiries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _usable(a: pd.DataFrame) -> pd.DataFrame:
    return a[a["iv"].notna() & a["liquid"]]


def smile(analysed: pd.DataFrame, expiry: object) -> pd.DataFrame:
    """OTM smile for one expiry: puts below the forward, calls above, sorted by strike."""
    a = _usable(analysed[analysed["expiry"] == expiry])
    if a.empty:
        return a
    s = float(a["underlying_price"].iloc[0])
    otm = a[((a["right"] == "P") & (a["strike"] <= s)) | ((a["right"] == "C") & (a["strike"] > s))]
    return otm.sort_values("strike")[["strike", "right", "log_moneyness", "iv", "iv_bid", "iv_ask", "delta", "t"]]


def atm_iv(analysed: pd.DataFrame) -> pd.DataFrame:
    """ATM IV per expiry: linear interpolation in log-moneyness of OTM IVs bracketing zero, both sides quoted."""
    rows = []
    for exp, _ in analysed.groupby("expiry"):
        sm = smile(analysed, exp)
        if len(sm) < 2:
            continue
        lm, iv = sm["log_moneyness"].to_numpy(), sm["iv"].to_numpy()
        if lm.min() > 0 or lm.max() < 0:
            continue  # zero is not bracketed; no extrapolation
        rows.append({"expiry": exp, "t": float(sm["t"].iloc[0]), "atm_iv": float(np.interp(0.0, lm, iv)),
                     "n_strikes": len(sm)})
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["expiry", "t", "atm_iv", "n_strikes"])


def constant_maturity_iv(term: pd.DataFrame, days: int) -> float:
    """Interpolate total variance (iv^2 t) linearly in t between the two expiries bracketing ``days``.
    Returns NaN if the target is outside the quoted expiries."""
    if term.empty:
        return float("nan")
    t = days / 365.0
    ts, v = term["t"].to_numpy(), term["atm_iv"].to_numpy()
    if t < ts.min() or t > ts.max():
        return float("nan")
    tv = np.interp(t, ts, v**2 * ts)
    return float(np.sqrt(tv / t))


def delta_skew(analysed: pd.DataFrame, expiry: object, delta: float = 0.25) -> dict[str, float]:
    """IV of the ``delta`` put and call (interpolated in delta), the risk reversal and the butterfly."""
    a = _usable(analysed[analysed["expiry"] == expiry])
    out = {"put_iv": np.nan, "call_iv": np.nan, "risk_reversal": np.nan, "butterfly": np.nan}
    puts = a[a["right"] == "P"].dropna(subset=["delta"]).sort_values("delta")
    calls = a[a["right"] == "C"].dropna(subset=["delta"]).sort_values("delta")
    if len(puts) >= 2 and puts["delta"].min() <= -delta <= puts["delta"].max():
        out["put_iv"] = float(np.interp(-delta, puts["delta"], puts["iv"]))
    if len(calls) >= 2 and calls["delta"].min() <= delta <= calls["delta"].max():
        out["call_iv"] = float(np.interp(delta, calls["delta"], calls["iv"]))
    term = atm_iv(analysed)
    atm = term.loc[term["expiry"] == expiry, "atm_iv"]
    out["risk_reversal"] = out["call_iv"] - out["put_iv"]
    if not atm.empty:
        out["butterfly"] = (out["call_iv"] + out["put_iv"]) / 2 - float(atm.iloc[0])
    return out


def expected_move(analysed: pd.DataFrame, expiry: object) -> dict[str, float]:
    """Two expected-move measures for one expiry: the ATM straddle mid (market price of the move) and
    S * ATM IV * sqrt(t) (one standard deviation under the lognormal model)."""
    a = analysed[analysed["expiry"] == expiry]
    if a.empty:
        return {"straddle": np.nan, "one_sd": np.nan}
    s = float(a["underlying_price"].iloc[0])
    strikes = sorted(set(a.loc[a["right"] == "C", "strike"]) & set(a.loc[a["right"] == "P", "strike"]))
    if not strikes:
        return {"straddle": np.nan, "one_sd": np.nan}
    k = min(strikes, key=lambda x: abs(x - s))
    c = a[(a["right"] == "C") & (a["strike"] == k)]["mid"].iloc[0]
    p = a[(a["right"] == "P") & (a["strike"] == k)]["mid"].iloc[0]
    term = atm_iv(analysed)
    row = term[term["expiry"] == expiry]
    one_sd = float(s * row["atm_iv"].iloc[0] * np.sqrt(row["t"].iloc[0])) if not row.empty else np.nan
    return {"straddle": float(c + p), "straddle_pct": float((c + p) / s), "one_sd": one_sd,
            "one_sd_pct": one_sd / s if np.isfinite(one_sd) else np.nan, "strike": float(k)}


def put_call_ratios(chain: pd.DataFrame) -> dict[str, float]:
    right = chain["right"] if "right" in chain else chain["option_right"]
    out: dict[str, float] = {}
    for col in ("volume", "open_interest"):
        if col in chain:
            c = chain.loc[right == "C", col].sum(min_count=1)
            p = chain.loc[right == "P", col].sum(min_count=1)
            out[f"put_call_{col}"] = float(p / c) if pd.notna(c) and c > 0 and pd.notna(p) else np.nan
    return out


def iv_rank_percentile(history: pd.Series, window: int = 252) -> pd.DataFrame:
    """Trailing IV rank ((x - min) / (max - min)) and percentile (share of past values below x), each using
    the current and previous ``window - 1`` observations only."""
    h = history.astype(float)
    lo = h.rolling(window, min_periods=window).min()
    hi = h.rolling(window, min_periods=window).max()
    rank = (h - lo) / (hi - lo)
    pct = h.rolling(window, min_periods=window).apply(lambda x: float((x[:-1] < x[-1]).mean()), raw=True)
    return pd.DataFrame({"iv_rank": rank, "iv_percentile": pct})
