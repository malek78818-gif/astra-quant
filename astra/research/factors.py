"""Factor models: time-series regressions on supplied factor returns, and Fama-MacBeth cross-sectional
regressions on characteristics. Factor returns are never generated here; they must come from data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.research.regression import ols
from astra.research.result import ResearchResult, default_hac_lags, make_estimate, newey_west_se, require_n


def time_series_factor_model(
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    *,
    data_source: str,
    risk_free: pd.Series | None = None,
    periods_per_year: int = 252,
    confidence: float = 0.95,
) -> ResearchResult:
    """Regress excess asset returns on factor returns. Alpha is reported per period and annualised."""
    y = asset_returns.astype(float)
    if risk_free is not None:
        y = pd.Series(y - risk_free.reindex(y.index), name=asset_returns.name)
    res = ols(y, factor_returns, data_source=data_source, confidence=confidence,
              question="How much of the return is explained by the factors, and is there residual alpha?")
    a = res.estimate("const")
    ann = periods_per_year
    assert a.std_error is not None
    res.estimates.append(make_estimate("alpha_annualised", a.value * ann, a.std_error * ann, res.n_obs - 1,
                                       confidence, "simple annualisation of the per-period intercept"))
    resid = res.history["resid"] if res.history is not None else pd.Series(dtype=float)
    res.diagnostics["residual_vol_annualised"] = float(resid.std() * np.sqrt(ann))
    res.module = "factors.time_series"
    res.assumptions.append("Factor returns are tradable excess returns measured over the same periods")
    res.inputs["risk_free_subtracted"] = risk_free is not None
    res.limitations.append("Alpha is relative to the chosen factors only; omitted factors show up as alpha")
    return res


def fama_macbeth(
    panel: pd.DataFrame,
    *,
    target: str,
    characteristics: list[str],
    data_source: str,
    date_col: str = "date",
    standardise: bool = True,
    min_names: int = 30,
    hac_lags: int | None = None,
    confidence: float = 0.95,
) -> ResearchResult:
    """Per-date OLS of ``target`` (a forward return) on characteristics known at the date, then a time-series
    t-test of the average slope with Newey-West errors (set ``hac_lags`` >= horizon - 1 for overlapping targets).
    """
    lambdas = []
    for d, g in panel.groupby(date_col, sort=True):
        g = g[[target, *characteristics]].dropna()
        if len(g) < max(min_names, len(characteristics) + 2):
            continue
        x = g[characteristics].to_numpy(dtype=float)
        if standardise:
            sd = x.std(axis=0, ddof=1)
            if (sd == 0).any():
                continue
            x = (x - x.mean(axis=0)) / sd
        xmat = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(xmat, g[target].to_numpy(dtype=float), rcond=None)
        lambdas.append(pd.Series(coef, index=["const", *characteristics], name=d))
    lam = pd.DataFrame(lambdas)
    require_n(len(lam), 24, "fama_macbeth periods")
    lags = default_hac_lags(len(lam)) if hac_lags is None else hac_lags
    ests = [make_estimate(c, float(lam[c].mean()), newey_west_se(lam[c].to_numpy(), lags), len(lam) - 1, confidence)
            for c in lam.columns]
    return ResearchResult(
        module="factors.fama_macbeth",
        question="Which characteristics are priced in the cross-section of forward returns?",
        data_source=data_source,
        assumptions=["Characteristics observable at the cross-section date",
                     "Linear cross-sectional relation each period",
                     f"Newey-West errors on the slope series with {lags} lags",
                     "Characteristics z-scored each date" if standardise else "Raw characteristics"],
        inputs={"target": target, "characteristics": characteristics, "periods": len(lam),
                "start": str(lam.index.min()), "end": str(lam.index.max())},
        n_obs=len(lam),
        estimates=ests,
        diagnostics={"share_positive": {c: float((lam[c] > 0).mean()) for c in characteristics}},
        history=lam,
        limitations=["Errors-in-variables bias when characteristics are estimated (e.g. betas)",
                     "Equal weight per name; small caps dominate unless the panel is filtered"],
        confidence=confidence,
    )
