"""Linear and logistic regression with autocorrelation- and heteroskedasticity-robust inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from astra.research.result import Estimate, ResearchResult, default_hac_lags, make_estimate, require_n

MIN_OBS = 30


def _align(y: pd.Series, x: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    df = pd.concat([y.rename("__y__"), x], axis=1, join="inner").dropna()
    return df["__y__"], df.drop(columns="__y__")


def ols(
    y: pd.Series,
    x: pd.DataFrame,
    *,
    data_source: str,
    hac_lags: int | None = None,
    add_constant: bool = True,
    confidence: float = 0.95,
    question: str = "Linear relationship between the target and the regressors",
) -> ResearchResult:
    """OLS with Newey-West standard errors (``hac_lags`` defaults to the NW 1994 rule).

    Overlapping targets (for example 20-day forward returns sampled daily) need at least ``horizon - 1`` lags;
    pass them explicitly.
    """
    yy, xx = _align(y, x)
    require_n(len(yy), MIN_OBS + xx.shape[1], "ols")
    lags = default_hac_lags(len(yy)) if hac_lags is None else hac_lags
    exog = sm.add_constant(xx, has_constant="add") if add_constant else xx
    fit = sm.OLS(yy.to_numpy(), exog.to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    names = list(exog.columns)
    df_resid = float(fit.df_resid)
    ests = [
        make_estimate(n, float(b), float(s), df_resid, confidence)
        for n, b, s in zip(names, fit.params, fit.bse, strict=True)
    ]
    resid = pd.Series(fit.resid, index=yy.index)
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson, jarque_bera

    bp = het_breuschpagan(fit.resid, exog.to_numpy())
    jb = jarque_bera(fit.resid)
    lb = acorr_ljungbox(fit.resid, lags=[min(10, len(yy) // 5)])
    return ResearchResult(
        module="regression.ols",
        question=question,
        data_source=data_source,
        assumptions=[
            "Linear conditional mean",
            "Regressors known at the time the target starts (no look-ahead in x)",
            f"Newey-West HAC covariance with {lags} lags",
            "Stationary regressors and target",
        ],
        inputs={"target": y.name, "regressors": list(xx.columns), "hac_lags": lags,
                "start": str(yy.index.min()), "end": str(yy.index.max())},
        n_obs=len(yy),
        estimates=ests,
        diagnostics={
            "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj),
            "durbin_watson": float(durbin_watson(fit.resid)),
            "breusch_pagan_p": float(bp[1]), "jarque_bera_p": float(jb[1]),
            "ljung_box_p": float(lb["lb_pvalue"].iloc[0]),
        },
        history=pd.DataFrame({"fitted": fit.fittedvalues, "resid": resid.to_numpy()}, index=yy.index),
        limitations=[
            "In-sample fit; R-squared is not a forecast of out-of-sample accuracy",
            "Coefficients are associations, not causal effects",
        ],
        confidence=confidence,
    )


def logit(
    y: pd.Series,
    x: pd.DataFrame,
    *,
    data_source: str,
    confidence: float = 0.95,
    question: str = "Probability of the event as a function of the regressors",
) -> ResearchResult:
    """Logistic regression with heteroskedasticity-robust (HC1) standard errors. ``y`` must be 0/1."""
    yy, xx = _align(y, x)
    require_n(len(yy), MIN_OBS + xx.shape[1], "logit")
    vals = set(np.unique(yy.to_numpy()))
    if not vals <= {0.0, 1.0} or len(vals) < 2:
        raise ValueError("logit target must contain both 0 and 1 and nothing else")
    exog = sm.add_constant(xx, has_constant="add")
    fit = sm.Logit(yy.to_numpy(), exog.to_numpy()).fit(disp=0, cov_type="HC1")
    names = list(exog.columns)
    ests: list[Estimate] = [
        make_estimate(n, float(b), float(s), None, confidence)
        for n, b, s in zip(names, fit.params, fit.bse, strict=True)
    ]
    p = fit.predict(exog.to_numpy())
    brier = float(np.mean((p - yy.to_numpy()) ** 2))
    base = float(yy.mean())
    return ResearchResult(
        module="regression.logit",
        question=question,
        data_source=data_source,
        assumptions=["Log-odds linear in the regressors", "Independent observations (no HAC correction)",
                     "Regressors known when the outcome window starts"],
        inputs={"target": y.name, "regressors": list(xx.columns),
                "start": str(yy.index.min()), "end": str(yy.index.max())},
        n_obs=len(yy),
        estimates=ests,
        diagnostics={"pseudo_r2": float(fit.prsquared), "brier": brier,
                     "brier_base_rate": float(base * (1 - base)), "event_rate": base,
                     "converged": bool(fit.mle_retvals.get("converged", True))},
        history=pd.DataFrame({"prob": p, "outcome": yy.to_numpy()}, index=yy.index),
        limitations=["In-sample probabilities are optimistic; use M9 walk-forward for calibrated forecasts",
                     "Overlapping outcome windows make HC1 errors too small"],
        confidence=confidence,
    )
