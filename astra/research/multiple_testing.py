"""Multiple-testing corrections. Every batch of hypothesis tests should pass through one of these."""

from __future__ import annotations

import numpy as np
import pandas as pd


def benjamini_hochberg(p_values: pd.Series, q: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg false-discovery-rate control. Returns adjusted p-values and rejections."""
    p = p_values.dropna().astype(float)
    m = len(p)
    if m == 0:
        return pd.DataFrame(columns=["p_value", "p_adjusted", "reject"])
    order = np.argsort(p.to_numpy())
    ranked = p.to_numpy()[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(m)
    out[order] = adj
    return pd.DataFrame({"p_value": p.to_numpy(), "p_adjusted": out, "reject": out <= q}, index=p.index)


def holm(p_values: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Holm-Bonferroni family-wise error control."""
    p = p_values.dropna().astype(float)
    m = len(p)
    if m == 0:
        return pd.DataFrame(columns=["p_value", "p_adjusted", "reject"])
    order = np.argsort(p.to_numpy())
    ranked = p.to_numpy()[order]
    adj = np.maximum.accumulate(ranked * (m - np.arange(m)))
    adj = np.clip(adj, 0, 1)
    out = np.empty(m)
    out[order] = adj
    return pd.DataFrame({"p_value": p.to_numpy(), "p_adjusted": out, "reject": out <= alpha}, index=p.index)
