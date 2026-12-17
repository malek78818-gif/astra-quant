"""Cointegration (Engle-Granger, Johansen) and pairs analysis with a formation/test split."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from astra.research.mean_reversion import half_life
from astra.research.result import Estimate, ResearchResult, make_estimate, require_n


def _logs(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.dropna().astype(float)
    if (p <= 0).to_numpy().any():
        raise ValueError("prices must be positive")
    return pd.DataFrame(np.log(p.to_numpy()), index=p.index, columns=p.columns)


def engle_granger(prices: pd.DataFrame, *, data_source: str, confidence: float = 0.95) -> ResearchResult:
    """Two-step Engle-Granger test on log prices of exactly two assets (y = first column)."""
    if prices.shape[1] != 2:
        raise ValueError("engle_granger takes exactly two price columns")
    lp = _logs(prices)
    require_n(len(lp), 100, "engle_granger")
    y, x = lp.columns
    fit = sm.OLS(lp[y].to_numpy(), sm.add_constant(lp[x].to_numpy())).fit()
    t_stat, p, crit = coint(lp[y].to_numpy(), lp[x].to_numpy(), trend="c", autolag="aic")
    spread = lp[y] - fit.params[1] * lp[x] - fit.params[0]
    slope, hl = half_life(spread, confidence)
    return ResearchResult(
        module="cointegration.engle_granger",
        question=f"Are log {y} and log {x} cointegrated?",
        data_source=data_source,
        assumptions=["Constant hedge ratio over the sample", "Both series I(1)",
                     "MacKinnon critical values (the hedge-ratio t-stat is not standard and is not reported)"],
        inputs={"y": y, "x": x, "start": str(lp.index.min()), "end": str(lp.index.max())},
        n_obs=len(lp),
        estimates=[
            Estimate("hedge_ratio", float(fit.params[1]), note="OLS point estimate; inference invalid under I(1)"),
            Estimate("eg_stat", float(t_stat), p_value=float(p), note="H0: no cointegration"),
            hl,
        ],
        diagnostics={"critical_values": {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])},
                     "spread_std": float(spread.std())},
        history=pd.DataFrame({"spread": spread}),
        limitations=["The result depends on which series is the dependent variable",
                     "In-sample hedge ratio; see pairs_study for an out-of-sample check"],
        confidence=confidence,
    )


def johansen(
    prices: pd.DataFrame, *, data_source: str, k_ar_diff: int = 1, det_order: int = 0
) -> ResearchResult:
    """Johansen trace test on log prices; reports the cointegration rank at 95%.

    ``det_order`` 0 allows an unrestricted constant, -1 none. With driftless prices the unrestricted constant
    over-rejects the last hypothesis in finite samples, so a full-rank answer deserves suspicion.
    """
    lp = _logs(prices)
    require_n(len(lp), 100, "johansen")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)  # tiny imaginary parts from eig
        res = coint_johansen(lp.to_numpy(), det_order=det_order, k_ar_diff=k_ar_diff)
    ests = []
    rank = 0
    for r, (stat, cv) in enumerate(zip(np.real(res.lr1), res.cvt, strict=True)):
        ests.append(Estimate(f"trace_r<={r}", float(stat), note=f"95% critical value {cv[1]:.3f}"))
        if stat > cv[1] and rank == r:
            rank = r + 1
    vec = np.real(res.evec[:, 0] / res.evec[0, 0])
    return ResearchResult(
        module="cointegration.johansen",
        question="How many cointegrating relationships link these series?",
        data_source=data_source,
        assumptions=[
            f"VECM, deterministic order {det_order}",
            f"{k_ar_diff} lagged differences",
            "Gaussian errors for critical values",
        ],
        inputs={"series": list(prices.columns), "start": str(lp.index.min()), "end": str(lp.index.max())},
        n_obs=len(lp),
        estimates=ests,
        diagnostics={"rank_95": rank, "first_vector": dict(zip(prices.columns, map(float, vec), strict=True)),
                     "eigenvalues": [float(np.real(v)) for v in res.eig]},
        limitations=["Trace test is sensitive to lag length and deterministic terms",
                     "Only 95% decisions are summarised; p-values are not available from the tables"],
    )


def pairs_study(
    prices: pd.DataFrame,
    *,
    data_source: str,
    formation_end: pd.Timestamp | str,
    entry_z: float = 2.0,
    confidence: float = 0.95,
) -> ResearchResult:
    """Estimate the hedge ratio, spread mean and spread volatility on the formation window only, then apply
    them unchanged to the test window. Nothing from the test window feeds the parameters."""
    if prices.shape[1] != 2:
        raise ValueError("pairs_study takes exactly two price columns")
    lp = _logs(prices)
    cut = pd.Timestamp(formation_end)
    form, test = lp[lp.index <= cut], lp[lp.index > cut]
    require_n(len(form), 120, "pairs_study formation window")
    require_n(len(test), 40, "pairs_study test window")
    y, x = lp.columns
    fit = sm.OLS(form[y].to_numpy(), sm.add_constant(form[x].to_numpy())).fit()
    a, b = float(fit.params[0]), float(fit.params[1])
    spread = lp[y] - b * lp[x] - a
    mu, sd = float(spread[form.index].mean()), float(spread[form.index].std(ddof=1))
    z = (spread - mu) / sd
    _, p_form, _ = coint(form[y].to_numpy(), form[x].to_numpy(), trend="c", autolag="aic")
    _, hl_form = half_life(spread[form.index], confidence)
    test_spread = spread[test.index]
    adf_test_p = float(adfuller(test_spread.to_numpy(), autolag="AIC", result_object=False)[1])
    zt = z[test.index]
    # Mean of the next-day spread change after an extreme z: negative after z > entry means reversion.
    dnext = spread.diff().shift(-1)[test.index]
    hi_mask, lo_mask = zt > entry_z, zt < -entry_z
    after_hi = dnext[hi_mask].dropna()
    after_lo = dnext[lo_mask].dropna()
    ests = [
        Estimate("hedge_ratio", b, note="formation window"),
        Estimate("eg_formation", float("nan"), p_value=float(p_form), note="H0: no cointegration (formation)"),
        hl_form,
        Estimate("adf_test_window", float("nan"), p_value=adf_test_p,
                 note="ADF on the out-of-sample spread using formation parameters"),
    ]
    if len(after_hi) > 2:
        ests.append(make_estimate("next_day_change_after_high_z", float(after_hi.mean()),
                                  float(after_hi.std(ddof=1) / np.sqrt(len(after_hi))), len(after_hi) - 1,
                                  confidence))
    if len(after_lo) > 2:
        ests.append(make_estimate("next_day_change_after_low_z", float(after_lo.mean()),
                                  float(after_lo.std(ddof=1) / np.sqrt(len(after_lo))), len(after_lo) - 1,
                                  confidence))
    hist = pd.DataFrame({"spread": spread, "z": z, "window": np.where(lp.index <= cut, "formation", "test")})
    return ResearchResult(
        module="cointegration.pairs",
        question=f"Does the {y}/{x} spread keep mean-reverting after the formation window?",
        data_source=data_source,
        assumptions=["Static hedge ratio from formation-window OLS on log prices",
                     "Spread mean and volatility frozen at formation values", f"Extremes defined as |z| > {entry_z}"],
        inputs={"y": y, "x": x, "formation_end": str(cut.date()), "formation_n": len(form), "test_n": len(test)},
        n_obs=len(lp),
        estimates=ests,
        diagnostics={"test_share_extreme": float((hi_mask | lo_mask).mean()),
                     "test_spread_drift": float(test_spread.iloc[-1] - test_spread.iloc[0]),
                     "formation_spread_std": sd},
        history=hist,
        limitations=["Pair selection over many candidates inflates false discoveries; correct with BH",
                     "Statistics only: costs, borrow and execution are handled in the M7 backtester",
                     "Relationships break; a significant formation test does not guarantee test-window reversion"],
        confidence=confidence,
    )
