"""Exposure, concentration, sector and greeks aggregation, and limit checks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def concentration(weights: pd.Series) -> dict[str, float]:
    w = weights[weights != 0]
    a = w.abs()
    share = a / a.sum() if a.sum() > 0 else a
    hhi = float((share**2).sum())
    return {"gross": float(a.sum()), "net": float(w.sum()), "long": float(w[w > 0].sum()),
            "short": float(w[w < 0].sum()), "largest": float(a.max()) if len(a) else 0.0,
            "top5_share": float(share.nlargest(5).sum()), "hhi": hhi,
            "effective_n": float(1 / hhi) if hhi > 0 else 0.0, "n_positions": int(len(w))}


def sector_exposure(weights: pd.Series, sectors: pd.Series) -> pd.DataFrame:
    """Net and gross weight per sector; names without a sector are grouped as 'Unclassified', not dropped."""
    sec = sectors.reindex(weights.index).fillna("Unclassified")
    df = pd.DataFrame({"w": weights, "sector": sec})
    out = pd.DataFrame(df.groupby("sector")["w"].agg(net="sum", gross=lambda x: x.abs().sum(), n="count"))
    return out.sort_values(by="gross", ascending=False)


def beta_exposure(weights: pd.Series, betas: pd.Series) -> float:
    b = betas.reindex(weights.index)
    if b.isna().any():
        raise ValueError(f"missing betas for {list(b[b.isna()].index)}")
    return float((weights * b).sum())


def aggregate_greeks(legs: pd.DataFrame, spots: pd.Series) -> pd.DataFrame:
    """``legs``: underlying, contracts (signed), multiplier, delta, gamma, vega, theta (per share; vega per
    1.00 vol, theta per year). Output per underlying in dollars: delta, gamma per 1% move, vega per vol point,
    theta per calendar day."""
    d = legs.copy()
    s = d["underlying"].map(spots).astype(float)
    n = d["contracts"] * d["multiplier"]
    d["delta_dollars"] = n * d["delta"] * s
    d["gamma_dollars_1pct"] = n * d["gamma"] * (s * 0.01) * s  # change in delta dollars for a 1% move
    d["vega_per_point"] = n * d["vega"] / 100
    d["theta_per_day"] = n * d["theta"] / 365
    cols = ["delta_dollars", "gamma_dollars_1pct", "vega_per_point", "theta_per_day"]
    out = d.groupby("underlying")[cols].sum()
    out.loc["TOTAL"] = out.sum()
    return out


@dataclass(frozen=True)
class RiskLimits:
    max_gross: float = 1.0
    max_position: float = 0.10
    max_sector_gross: float = 0.35
    max_var_99: float = 0.03
    min_effective_n: float = 8.0


def check_limits(weights: pd.Series, limits: RiskLimits, *, sectors: pd.Series | None = None,
                 var_99: float | None = None) -> pd.DataFrame:
    c = concentration(weights)
    rows = [("gross_exposure", c["gross"], limits.max_gross, c["gross"] <= limits.max_gross + 1e-12),
            ("largest_position", c["largest"], limits.max_position, c["largest"] <= limits.max_position + 1e-12),
            ("effective_n", c["effective_n"], limits.min_effective_n, c["effective_n"] >= limits.min_effective_n)]
    if sectors is not None:
        se = sector_exposure(weights, sectors)
        worst = float(se["gross"].max()) if len(se) else 0.0
        rows.append(("max_sector_gross", worst, limits.max_sector_gross, worst <= limits.max_sector_gross + 1e-12))
    if var_99 is not None:
        rows.append(("var_99_daily", var_99, limits.max_var_99, var_99 <= limits.max_var_99))
    return pd.DataFrame(rows, columns=["check", "value", "limit", "ok"]).assign(ok=lambda x: x["ok"].astype(bool))
