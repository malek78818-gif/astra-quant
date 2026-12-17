"""Two-state Markov-switching model of returns. Only filtered probabilities (data up to t) are point-in-time;
smoothed probabilities use the whole sample and are labelled as such."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from astra.research.result import Estimate, ResearchResult, clean_series, require_n


def markov_regimes(
    returns: pd.Series,
    *,
    data_source: str,
    fit_end: pd.Timestamp | str | None = None,
    periods_per_year: int = 252,
    seed: int = 7,
) -> ResearchResult:
    """Fit a 2-regime switching-mean, switching-variance model on the fit window, then filter the full series
    with frozen parameters. Regime 0 is always the lower-volatility state."""
    r = clean_series(returns, "returns")
    fit_r = r if fit_end is None else r[r.index <= pd.Timestamp(fit_end)]
    require_n(len(fit_r), 250, "markov_regimes fit window")
    scale = 100.0
    mod = MarkovRegression(fit_r.to_numpy() * scale, k_regimes=2, trend="c", switching_variance=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(search_reps=20, disp=False, rng=seed)
    params = pd.Series(res.params, index=mod.param_names)
    s2 = np.array([params["sigma2[0]"], params["sigma2[1]"]])
    lo = int(np.argmin(s2))
    hi = 1 - lo
    # statsmodels parameterises p[i->0]; derive both stay probabilities explicitly.
    p_lo_lo = float(params[f"p[{lo}->0]"]) if lo == 0 else 1 - float(params[f"p[{lo}->0]"])
    p_hi_hi = float(params[f"p[{hi}->0]"]) if hi == 0 else 1 - float(params[f"p[{hi}->0]"])
    full = MarkovRegression(r.to_numpy() * scale, k_regimes=2, trend="c", switching_variance=True)
    filt = full.filter(res.params)
    filtered_hi = filt.filtered_marginal_probabilities[:, hi]
    smoothed_hi = res.smoothed_marginal_probabilities[:, hi]
    ann = periods_per_year
    ests = [
        Estimate("low_vol_mean_annualised", float(params[f"const[{lo}]"]) / scale * ann),
        Estimate("high_vol_mean_annualised", float(params[f"const[{hi}]"]) / scale * ann),
        Estimate("low_vol_vol_annualised", float(np.sqrt(s2[lo] * ann)) / scale),
        Estimate("high_vol_vol_annualised", float(np.sqrt(s2[hi] * ann)) / scale),
        Estimate("stay_prob_low", p_lo_lo), Estimate("stay_prob_high", p_hi_hi),
        Estimate("expected_duration_low", 1 / (1 - p_lo_lo) if p_lo_lo < 1 else float("inf"), note="sessions"),
        Estimate("expected_duration_high", 1 / (1 - p_hi_hi) if p_hi_hi < 1 else float("inf"), note="sessions"),
    ]
    smoothed_col = pd.Series(np.nan, index=r.index)
    smoothed_col.iloc[: len(fit_r)] = smoothed_hi
    hist = pd.DataFrame({"filtered_prob_high_vol": filtered_hi, "smoothed_prob_high_vol_not_pit": smoothed_col,
                         "in_sample": r.index <= fit_r.index[-1]}, index=r.index)
    return ResearchResult(
        module="regimes.markov",
        question="Does the return series alternate between calm and turbulent regimes?",
        data_source=data_source,
        assumptions=["Two regimes with their own mean and variance", "First-order Markov transitions",
                     "Gaussian returns within a regime", "Parameters frozen after the fit window"],
        inputs={"series": returns.name, "fit_start": str(fit_r.index[0].date()),
                "fit_end": str(fit_r.index[-1].date())},
        n_obs=len(fit_r),
        estimates=ests,
        diagnostics={"log_likelihood": float(res.llf), "aic": float(res.aic),
                     "share_time_high_vol_filtered": float((filtered_hi > 0.5).mean())},
        history=hist,
        limitations=["Smoothed probabilities look ahead and must not be used as signals",
                     "Two regimes is a modelling choice; the likelihood can have several local optima"],
    )
