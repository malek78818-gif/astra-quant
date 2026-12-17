"""GARCH volatility modelling with the arch package. Parameters can be frozen at ``fit_end`` so that the
conditional volatility after that date is a genuine out-of-sample filter."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from astra.research.result import Estimate, ResearchResult, clean_series, make_estimate, require_n

SCALE = 100.0  # arch is numerically happier with percentage returns


def garch_filter(r: pd.Series, params: pd.Series, backcast: float) -> pd.Series:
    """GARCH(1,1) conditional volatility for the whole series with frozen parameters.

    Written out explicitly because ``arch``'s ``fix`` starts the recursion from a backcast built with the
    full-sample mean, which would leak later data into early volatilities. The start value here comes from
    the fit window only, matching what ``arch`` used during estimation.
    """
    mu, omega = float(params["mu"]), float(params["omega"])
    a, b = float(params["alpha[1]"]), float(params["beta[1]"])
    eps = r.to_numpy() - mu
    s2 = np.empty(len(eps))
    s2[0] = omega + (a + b) * backcast
    for t in range(1, len(eps)):
        s2[t] = omega + a * eps[t - 1] ** 2 + b * s2[t - 1]
    return pd.Series(np.sqrt(s2), index=r.index)


def garch_study(
    returns: pd.Series,
    *,
    data_source: str,
    fit_end: pd.Timestamp | str | None = None,
    dist: Literal["normal", "t", "skewt", "ged"] = "t",
    horizons: tuple[int, ...] = (1, 5, 21),
    periods_per_year: int = 252,
    confidence: float = 0.95,
) -> ResearchResult:
    """GARCH(1,1) with constant mean. Conditional volatility at t uses returns up to t-1 only."""
    r = clean_series(returns, "returns") * SCALE
    fit_sample = r if fit_end is None else r[r.index <= pd.Timestamp(fit_end)]
    require_n(len(fit_sample), 250, "garch_study fit window")
    lm_p = float(het_arch(fit_sample.to_numpy() - fit_sample.mean(), nlags=5, result_object=False)[1])
    model = arch_model(fit_sample, mean="constant", vol="garch", p=1, q=1, dist=dist)
    res = model.fit(disp="off", cov_type="robust")
    names = list(res.params.index)
    ests = [make_estimate(n, float(res.params[n]), float(res.std_err[n]), None, confidence) for n in names]
    a, b = float(res.params["alpha[1]"]), float(res.params["beta[1]"])
    pers = a + b
    hl = float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else float("inf")
    uncond = float(np.sqrt(res.params["omega"] / (1 - pers))) / SCALE if pers < 1 else float("nan")
    ests += [Estimate("persistence", pers, note="alpha + beta"), Estimate("shock_half_life", hl, note="sessions"),
             Estimate("unconditional_vol_annualised", uncond * np.sqrt(periods_per_year))]
    cond = garch_filter(r, res.params, float(np.asarray(model.volatility.backcast(fit_sample - fit_sample.mean()))))
    cond = cond / SCALE * np.sqrt(periods_per_year)
    fc = res.forecast(horizon=max(horizons), reindex=False).variance.iloc[-1]
    for h in horizons:
        ests.append(Estimate(f"forecast_vol_{h}d_annualised",
                             float(np.sqrt(fc.iloc[:h].mean()) / SCALE * np.sqrt(periods_per_year)),
                             note=f"average variance over the next {h} sessions after {fit_sample.index[-1].date()}"))
    in_fit = cond.iloc[: len(fit_sample)] / np.sqrt(periods_per_year) * SCALE
    filter_gap = float(np.max(np.abs(in_fit.to_numpy() - np.asarray(res.conditional_volatility))))
    std_resid = pd.Series(np.asarray(res.resid) / np.asarray(res.conditional_volatility)).dropna()
    lb = acorr_ljungbox(std_resid, lags=[10])
    lb2 = acorr_ljungbox(std_resid**2, lags=[10])
    hist = pd.DataFrame({"cond_vol_annualised": cond, "in_sample": r.index <= fit_sample.index[-1]}, index=r.index)
    return ResearchResult(
        module="volatility.garch",
        question="How persistent is volatility, and what does the model forecast?",
        data_source=data_source,
        assumptions=["GARCH(1,1) with constant mean", f"{dist} innovations", "Robust (QML) standard errors",
                     "Parameters estimated on the fit window and frozen afterwards"],
        inputs={"series": returns.name, "fit_start": str(fit_sample.index[0].date()),
                "fit_end": str(fit_sample.index[-1].date()), "dist": dist},
        n_obs=len(fit_sample),
        estimates=ests,
        diagnostics={"arch_lm_p_before": lm_p, "ljung_box_std_resid_p": float(lb["lb_pvalue"].iloc[0]),
                     "ljung_box_sq_std_resid_p": float(lb2["lb_pvalue"].iloc[0]),
                     "log_likelihood": float(res.loglikelihood), "aic": float(res.aic),
                     "converged": int(res.convergence_flag) == 0,
                     "filter_max_gap_vs_arch_in_sample": filter_gap},
        history=hist,
        limitations=["Symmetric response to shocks; leverage effects need GJR/EGARCH",
                     "Forecasts revert to the unconditional level, which may itself shift"],
        confidence=confidence,
    )
