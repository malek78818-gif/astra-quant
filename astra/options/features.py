"""Options features per underlying and date, built from one analysed chain (point-in-time by construction),
plus trailing-history features (IV rank and percentile, IV minus realised volatility)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.options.surface import (
    atm_iv,
    constant_maturity_iv,
    delta_skew,
    expected_move,
    iv_rank_percentile,
    put_call_ratios,
)

FEATURES = {
    "atm_iv_30d": "Constant-maturity 30-day ATM IV (total-variance interpolation, no extrapolation)",
    "atm_iv_60d": "Constant-maturity 60-day ATM IV",
    "iv_term_slope": "atm_iv_60d minus atm_iv_30d",
    "skew_25d": "25-delta put IV minus 25-delta call IV at the expiry closest to 30 days",
    "expected_move_pct": "ATM straddle mid / underlying at the first expiry at least 7 days out",
    "put_call_volume": "Put volume / call volume across the chain",
    "put_call_open_interest": "Put OI / call OI (OI is as of the prior session)",
    "iv_rank_252": "Trailing 252-observation rank of atm_iv_30d",
    "iv_percentile_252": "Share of the previous 251 observations below today's atm_iv_30d",
    "iv_minus_rv21": "atm_iv_30d minus 21-day realised volatility",
}


def chain_features(analysed: pd.DataFrame) -> dict[str, float]:
    term = atm_iv(analysed)
    iv30, iv60 = constant_maturity_iv(term, 30), constant_maturity_iv(term, 60)
    out = {"atm_iv_30d": iv30, "atm_iv_60d": iv60, "iv_term_slope": iv60 - iv30}
    exps = analysed[["expiry", "t"]].drop_duplicates()
    if not exps.empty:
        near30 = exps.iloc[(exps["t"] - 30 / 365).abs().argsort().iloc[0]]["expiry"]
        sk = delta_skew(analysed, near30)
        out["skew_25d"] = sk["put_iv"] - sk["call_iv"]
        later = exps[exps["t"] >= 7 / 365].sort_values("t")
        out["expected_move_pct"] = (expected_move(analysed, later["expiry"].iloc[0]).get("straddle_pct", np.nan)
                                    if not later.empty else np.nan)
    pcr = put_call_ratios(analysed)
    out["put_call_volume"] = pcr.get("put_call_volume", np.nan)
    out["put_call_open_interest"] = pcr.get("put_call_open_interest", np.nan)
    return out


def history_features(daily: pd.DataFrame, rv21: pd.Series | None = None, window: int = 252) -> pd.DataFrame:
    """``daily`` is indexed by date with an ``atm_iv_30d`` column from :func:`chain_features`."""
    out = daily.copy()
    rp = iv_rank_percentile(out["atm_iv_30d"], window)
    out[f"iv_rank_{window}"] = rp["iv_rank"]
    out[f"iv_percentile_{window}"] = rp["iv_percentile"]
    if rv21 is not None:
        out["iv_minus_rv21"] = out["atm_iv_30d"] - rv21.reindex(out.index)
    return out
