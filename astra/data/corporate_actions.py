"""Backward price/volume adjustment from recorded corporate actions.

Convention (CRSP-style backward adjustment, the same one the data-quality engine reconciles against):

* Split with ratio r (new shares per old share, 2.0 for a 2-for-1): prices before the ex-date are multiplied
  by 1/r and volumes by r.
* Cash dividend D: prices before the ex-date are multiplied by (C - D) / C, where C is the unadjusted close on
  the last session before the ex-date. Volumes are unchanged.
* The factor for session t is the product of the factors of every action whose ex-date is after t.

Only the actions passed in are applied. The point-in-time store passes only actions known at ``as_of``, so a
backtest never sees a split before it was announced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

SPLIT_TYPES = {"split", "reverse_split", "stock_split"}
DIVIDEND_TYPES = {"dividend", "cash_dividend", "special_dividend"}


def _num(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


@dataclass
class AdjustmentResult:
    factors: pd.DataFrame  # session_date, split_factor, dividend_factor, price_factor, volume_factor
    problems: list[str] = field(default_factory=list)  # actions that could not be applied, and why


def compute_factors(bars: pd.DataFrame, actions: pd.DataFrame) -> AdjustmentResult:
    """Per-session cumulative backward factors for ONE security.

    ``bars`` needs session_date and unadjusted close; ``actions`` needs action_type, ex_date, ratio, amount.
    """
    b = bars[["session_date", "close"]].copy()
    b["session_date"] = pd.to_datetime(b["session_date"])
    b = b.sort_values("session_date").reset_index(drop=True)
    dates = b["session_date"].to_numpy()
    split_step = np.ones(len(b))  # factor applied to sessions strictly before this action
    div_step = np.ones(len(b))
    problems: list[str] = []
    events_split: list[tuple[np.datetime64, float]] = []
    events_div: list[tuple[np.datetime64, float]] = []

    acts = actions.copy() if actions is not None else pd.DataFrame()
    if not acts.empty:
        acts["ex_date"] = pd.to_datetime(acts["ex_date"])
        acts["action_type"] = acts["action_type"].str.lower()
    records: list[dict[str, Any]] = [{str(k): v for k, v in r.items()} for r in acts.to_dict("records")]
    for rec in records:
        a_type = str(rec["action_type"])
        ex_ts = pd.Timestamp(rec["ex_date"])
        ex_day = ex_ts.date()
        ex = np.datetime64(ex_ts)
        if a_type in SPLIT_TYPES:
            r = _num(rec.get("ratio"))
            if not np.isfinite(r) or r <= 0:
                problems.append(f"split on {ex_day} has invalid ratio {rec.get('ratio')!r}; not applied")
                continue
            events_split.append((ex, 1.0 / r))
        elif a_type in DIVIDEND_TYPES:
            d = _num(rec.get("amount"))
            prior = b[b["session_date"] < ex_ts]
            if not np.isfinite(d) or d < 0:
                problems.append(f"dividend on {ex_day} has invalid amount {rec.get('amount')!r}; not applied")
                continue
            if prior.empty or pd.isna(prior["close"].iloc[-1]):
                problems.append(f"dividend on {ex_day}: no prior close available; not applied")
                continue
            c = float(prior["close"].iloc[-1])
            if d >= c:
                problems.append(f"dividend on {ex_day} ({d}) >= prior close ({c}); not applied")
                continue
            events_div.append((ex, (c - d) / c))
        else:
            problems.append(f"{a_type} on {ex_day}: unsupported action type; not applied")

    # cumulative product over actions with ex_date > t
    for ex, f in events_split:
        split_step[dates < ex] *= f
    for ex, f in events_div:
        div_step[dates < ex] *= f
    out = pd.DataFrame({
        "session_date": b["session_date"],
        "split_factor": split_step,
        "dividend_factor": div_step,
    })
    out["price_factor"] = out["split_factor"] * out["dividend_factor"]
    out["volume_factor"] = 1.0 / out["split_factor"]
    return AdjustmentResult(out, problems)


def apply_adjustment(bars: pd.DataFrame, factors: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Return bars with adj_* columns. mode: 'none' | 'split' | 'total' (splits and dividends)."""
    if mode not in {"none", "split", "total"}:
        raise ValueError(f"Unknown adjustment mode {mode!r}")
    out = bars.copy()
    if mode == "none":
        return out
    f = factors.set_index("session_date")
    key = pd.to_datetime(out["session_date"])
    pf = key.map(f["split_factor"] if mode == "split" else f["price_factor"]).to_numpy(dtype=float)
    vf = key.map(f["volume_factor"]).to_numpy(dtype=float)
    for c in ("open", "high", "low", "close"):
        out[f"adj_{c}"] = out[c] * pf
    out["adj_volume"] = out["volume"] * vf
    out["adjustment_mode"] = mode
    return out
