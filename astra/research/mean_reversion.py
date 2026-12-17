"""Mean-reversion diagnostics: unit-root tests, AR(1) half-life, and the Lo-MacKinlay variance ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

from astra.research.result import Estimate, ResearchResult, clean_series, make_estimate, require_n


def half_life(x: pd.Series, confidence: float = 0.95) -> tuple[Estimate, Estimate]:
    """Fit dx_t = a + b x_{t-1} + e. Half-life = -ln 2 / ln(1 + b); infinite when b >= 0.

    The half-life interval maps the slope's interval through the (monotone) half-life function.
    """
    s = clean_series(x, "series")
    dx = s.diff().dropna()
    lag = s.shift(1).loc[dx.index]
    fit = sm.OLS(dx.to_numpy(), sm.add_constant(lag.to_numpy())).fit()
    b, se = float(fit.params[1]), float(fit.bse[1])
    slope = make_estimate("ar_slope", b, se, float(fit.df_resid), confidence)

    def hl(v: float) -> float:
        return float(-np.log(2) / np.log1p(v)) if -1 < v < 0 else float("inf")

    lo, hi = slope.ci_low, slope.ci_high
    assert lo is not None and hi is not None
    return slope, Estimate("half_life", hl(b), None, hl(lo), hl(hi), slope.p_value,
                           "sessions; interval mapped from the slope interval")


def variance_ratio(log_price: pd.Series, q: int) -> tuple[float, float, float]:
    """Lo-MacKinlay (1988) overlapping variance ratio with the heteroskedasticity-robust z statistic.

    Returns (VR, z, two-sided p). VR < 1 suggests mean reversion, VR > 1 trending.
    """
    x = clean_series(log_price, "log_price").to_numpy()
    r = np.diff(x)
    t = len(r)
    if t < 2 * q:
        raise ValueError("series too short for the variance ratio at this q")
    mu = (x[-1] - x[0]) / t
    dev = r - mu
    var_a = float(dev @ dev) / (t - 1)
    m = q * (t - q + 1) * (1 - q / t)
    xq = x[q:] - x[:-q] - q * mu
    var_c = float(xq @ xq) / m
    vr = var_c / var_a
    d2 = dev**2
    denom = float(d2.sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = t * float(d2[j:] @ d2[:-j]) / denom
        theta += (2 * (q - j) / q) ** 2 * delta
    z = np.sqrt(t) * (vr - 1) / np.sqrt(theta)
    return float(vr), float(z), float(2 * stats.norm.sf(abs(z)))


def mean_reversion_study(
    series: pd.Series,
    *,
    data_source: str,
    is_log_price: bool = False,
    vr_horizons: tuple[int, ...] = (2, 5, 10, 20),
    confidence: float = 0.95,
) -> ResearchResult:
    """ADF, KPSS, half-life and variance ratios for a price (logged here) or an already-built spread."""
    s = clean_series(series, "series")
    require_n(len(s), 100, "mean_reversion_study")
    x = s if is_log_price or (s <= 0).any() else pd.Series(np.log(s.to_numpy()), index=s.index)
    adf_stat, adf_p, adf_lags, _, adf_crit, _ = adfuller(x.to_numpy(), autolag="AIC", result_object=False)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS warns when p is outside its lookup table
        kpss_stat, kpss_p, _, _ = kpss(x.to_numpy(), regression="c", nlags="auto")
    slope, hl = half_life(x, confidence)
    ests = [Estimate("adf_stat", float(adf_stat), p_value=float(adf_p), note="H0: unit root"), slope, hl]
    for q in vr_horizons:
        if len(x) > 2 * q:
            vr, z, p = variance_ratio(x, q)
            ests.append(Estimate(f"variance_ratio_{q}", vr, p_value=p, note=f"z={z:.2f}; H0: VR=1"))
    return ResearchResult(
        module="mean_reversion",
        question="Does the series revert to a mean, and how fast?",
        data_source=data_source,
        assumptions=["AR(1) dynamics for the half-life", "Constant mean over the sample",
                     "Variance ratio robust to heteroskedasticity but assumes uncorrelated increments under H0"],
        inputs={"series": series.name, "start": str(s.index.min()), "end": str(s.index.max()),
                "transformed_to_log": x is not s, "vr_horizons": list(vr_horizons)},
        n_obs=len(x),
        estimates=ests,
        diagnostics={"adf_lags": int(adf_lags), "adf_critical": {k: float(v) for k, v in adf_crit.items()},
                     "kpss_stat": float(kpss_stat), "kpss_p": float(kpss_p),
                     "kpss_note": "H0: stationary; p is truncated to [0.01, 0.1]"},
        limitations=["Unit-root tests have low power in short samples",
                     "A full-sample half-life ignores structural breaks; check rolling estimates"],
        confidence=confidence,
    )
