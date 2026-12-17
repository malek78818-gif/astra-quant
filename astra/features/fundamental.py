"""Fundamental features from point-in-time fundamentals.

Inputs are long-format filings (security, line_item, fiscal_period, period_end, value, available_at) as returned
by ``PointInTimeStore.fundamentals(..., latest_only=False)``. For each session the latest filing with
``available_at`` at or before that session's close is used (``merge_asof``), so a 10-Q filed after the close is
first used the next session.

Trailing-twelve-month (TTM) values come from the ART dimension (as-reported trailing) where available.
Growth compares the latest value with the value reported for the period ending about one year earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NY = "America/New_York"
FLOW_ITEMS = ("revenue", "netinc", "gp", "opinc", "ncfo", "fcf", "eps")
STOCK_ITEMS = ("assets", "liabilities", "equity", "debt", "cashneq", "sharesbas")


def _wide(filings: pd.DataFrame, dimension: str) -> pd.DataFrame:
    f = filings[filings["fiscal_period"].astype(str).str.startswith(f"{dimension}:")]
    if f.empty:
        return pd.DataFrame()
    w = f.pivot_table(index=["security_id", "period_end", "available_at"], columns="line_item", values="value",
                      aggfunc="last").reset_index()
    return w.sort_values(["security_id", "available_at"])


def _yoy(w: pd.DataFrame, item: str) -> pd.Series:
    """Growth vs the period ending 330-400 days earlier, using only filings available by then."""
    out = pd.Series(np.nan, index=w.index)
    if item not in w:
        return out
    for _sid, g in w.groupby("security_id"):
        pe = pd.to_datetime(g["period_end"]).to_numpy()
        vals = g[item].to_numpy(dtype=float)
        for i in range(len(g)):
            age = (pe[i] - pe[: i + 1]) / np.timedelta64(1, "D")
            prior = np.where((age >= 330) & (age <= 400))[0]
            if len(prior) and vals[prior[-1]] not in (0.0,) and not np.isnan(vals[prior[-1]]):
                out.loc[g.index[i]] = vals[i] / abs(vals[prior[-1]]) - 1.0
    return out


def fundamental_features(filings: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Session-level fundamental features.

    ``prices``: security_id, session_date, close (UNADJUSTED close, so it matches per-share filings at that time).
    Returns security_id, session_date and feature columns.
    """
    cols = ["rev_growth_yoy", "eps_growth_yoy", "gross_margin", "op_margin", "net_margin", "fcf_margin",
            "debt_to_equity", "cash_to_assets", "pe_ttm", "ps_ttm", "pb", "fcf_yield"]
    base = prices[["security_id", "session_date", "close"]].copy()
    if filings is None or filings.empty:
        return base.drop(columns="close").assign(**{c: np.nan for c in cols})
    filings = filings.copy()
    filings["available_at"] = pd.to_datetime(filings["available_at"], utc=True)
    ttm = _wide(filings, "ART")
    q = _wide(filings, "ARQ")
    if not ttm.empty:
        ttm["rev_growth_yoy"] = _yoy(ttm, "revenue")
        ttm["eps_growth_yoy"] = _yoy(ttm, "eps")
        for name, num in (("gross_margin", "gp"), ("op_margin", "opinc"), ("net_margin", "netinc"),
                          ("fcf_margin", "fcf")):
            ttm[name] = ttm[num] / ttm["revenue"] if num in ttm and "revenue" in ttm else np.nan
    if not q.empty:
        q["debt_to_equity"] = q["debt"] / q["equity"] if {"debt", "equity"} <= set(q) else np.nan
        q["cash_to_assets"] = q["cashneq"] / q["assets"] if {"cashneq", "assets"} <= set(q) else np.nan
    # session close in UTC, the moment features are computed
    base["ts"] = (pd.to_datetime(base["session_date"]) + pd.Timedelta(hours=16)).dt.tz_localize(NY).dt.tz_convert("UTC")
    base = base.sort_values("ts")
    out = base
    for w, keep in ((ttm, ["rev_growth_yoy", "eps_growth_yoy", "gross_margin", "op_margin", "net_margin",
                           "fcf_margin", "netinc", "revenue", "fcf"]),
                    (q, ["debt_to_equity", "cash_to_assets", "equity", "sharesbas"])):
        if w.empty:
            out = out.assign(**{k: np.nan for k in keep})
            continue
        w2 = w.assign(ts=w["available_at"]).sort_values("ts")
        present = [k for k in keep if k in w2]
        out = pd.merge_asof(out, w2[["security_id", "ts", *present]], on="ts", by="security_id",
                            direction="backward")
        out = out.assign(**{k: np.nan for k in keep if k not in present})
    shares = out["sharesbas"]
    mcap = out["close"] * shares
    out["pe_ttm"] = (mcap / out["netinc"]).where(out["netinc"] > 0)
    out["ps_ttm"] = (mcap / out["revenue"]).where(out["revenue"] > 0)
    out["pb"] = (mcap / out["equity"]).where(out["equity"] > 0)
    out["fcf_yield"] = out["fcf"] / mcap
    return out[["security_id", "session_date", *cols]].sort_values(["security_id", "session_date"]).reset_index(
        drop=True)
