"""Prediction targets. A decision made after the close of t can trade at the open of t+1 at the earliest, so
every target starts at the open of t+1 and ends at the close of t+h. ``label_end`` records the last session a
label depends on; cross-validation purges training rows whose label overlaps the test period."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_targets(open_adj: pd.DataFrame, close_adj: pd.DataFrame, low_adj: pd.DataFrame | None = None, *,
                    horizons: tuple[int, ...] = (5, 20, 60), threshold: float = 0.02,
                    adverse: float = 0.05) -> pd.DataFrame:
    """Wide adjusted price frames (sessions x symbols) in, long frame indexed (symbol, session_date) out.

    For each horizon h: ``fwd_ret_h`` (open t+1 to close t+h), ``up_h`` (return > 0), ``exceed_h`` (return >
    ``threshold``), ``fwd_vol_h`` (annualised std of daily close-to-close returns over t+1..t+h, h >= 5) and
    ``adverse_h`` (lowest low over t+1..t+h at least ``adverse`` below the entry open)."""
    sessions = close_adj.index
    entry = open_adj.shift(-1)
    daily = pd.DataFrame(np.log(close_adj.to_numpy()), index=close_adj.index, columns=close_adj.columns).diff()
    out = []
    for h in horizons:
        exit_ = close_adj.shift(-h)
        r = exit_ / entry - 1
        cols = {f"fwd_ret_{h}": r, f"up_{h}": (r > 0).astype(float).where(r.notna()),
                f"exceed_{h}": (r > threshold).astype(float).where(r.notna())}
        if h >= 5:
            fv = daily.rolling(h).std(ddof=1).shift(-h) * np.sqrt(252)
            cols[f"fwd_vol_{h}"] = fv.where(r.notna())
        if low_adj is not None:
            worst = low_adj[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)
            cols[f"adverse_{h}"] = ((worst / entry - 1) <= -adverse).astype(float).where(r.notna())
        end = pd.Series(sessions, index=sessions).shift(-h)
        frames = []
        for name, wide in cols.items():
            st = pd.Series(wide.stack(future_stack=True), name=name)
            frames.append(st)
        df = pd.concat(frames, axis=1)
        df[f"label_end_{h}"] = df.index.get_level_values(0).map(end.to_dict())
        out.append(df)
    res = pd.concat(out, axis=1)
    res.index = res.index.set_names(["session_date", "symbol"])
    final: pd.DataFrame = res.swaplevel().sort_index()
    return final
