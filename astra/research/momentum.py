"""Momentum studies: time-series (own past return predicts own future return) and cross-sectional
(past winners minus past losers). Signals use prices up to the formation date only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from astra.research.regression import ols
from astra.research.result import (
    Estimate,
    ResearchResult,
    clean_series,
    default_hac_lags,
    make_estimate,
    newey_west_se,
    require_n,
)


def time_series_momentum(
    close: pd.Series,
    *,
    data_source: str,
    lookback: int = 252,
    skip: int = 21,
    horizon: int = 21,
    confidence: float = 0.95,
) -> ResearchResult:
    """Regress the next ``horizon``-day log return on the trailing ``lookback`` return excluding the last
    ``skip`` days, sampled every ``horizon`` days so targets do not overlap."""
    c = clean_series(close, "close")
    lp = pd.Series(np.log(c.to_numpy()), index=c.index)
    signal = lp.shift(skip) - lp.shift(lookback)
    target = lp.shift(-horizon) - lp
    df = pd.DataFrame({"signal": signal, "target": target}).dropna().iloc[::horizon]
    require_n(len(df), 24, "time_series_momentum")
    reg = ols(df["target"], df[["signal"]], data_source=data_source, confidence=confidence,
              question="Does the trailing return predict the next-period return?")
    hits = int((np.sign(df["signal"]) == np.sign(df["target"])).sum())
    binom = stats.binomtest(hits, len(df), 0.5, alternative="greater")
    hit_ci = binom.proportion_ci(confidence_level=confidence)
    reg.estimates.append(Estimate("sign_hit_rate", hits / len(df), None, float(hit_ci.low), float(hit_ci.high),
                                  float(binom.pvalue), "one-sided binomial test against 0.5"))
    reg.module = "momentum.time_series"
    reg.assumptions += [f"Formation window t-{lookback} to t-{skip}; holding t to t+{horizon}",
                        "Close-to-close log returns; no costs (research statistic, not a backtest)"]
    reg.inputs.update({"symbol": close.name, "lookback": lookback, "skip": skip, "horizon": horizon})
    reg.limitations += ["Single-asset test has few independent observations; wide intervals are expected"]
    return reg


def _forward_return_with_delisting(close: pd.DataFrame, t: int, horizon: int) -> tuple[pd.Series, int]:
    """Return from close at row t to close at t+horizon. A name that stops trading inside the window is
    closed at its last available price rather than dropped, so delisted losers stay in the sample."""
    window = close.iloc[t + 1 : t + horizon + 1]
    end = window.iloc[-1]
    last = window.ffill().iloc[-1]
    truncated = int((end.isna() & last.notna()).sum())
    return last / close.iloc[t] - 1, truncated


def cross_sectional_momentum(
    closes: pd.DataFrame,
    *,
    data_source: str,
    lookback: int = 252,
    skip: int = 21,
    horizon: int = 21,
    n_quantiles: int = 5,
    min_names: int = 20,
    confidence: float = 0.95,
) -> ResearchResult:
    """Equal-weight top-minus-bottom quantile spread of forward returns, rebalanced every ``horizon`` days.

    ``closes`` is a wide frame (sessions x symbols) of total-return-adjusted closes as known at each date.
    """
    closes = closes.sort_index().astype(float)
    rows = []
    truncated_total = 0
    for t in range(lookback, len(closes) - horizon, horizon):
        past = closes.iloc[t - skip] / closes.iloc[t - lookback] - 1
        past = past[closes.iloc[t].notna()].dropna()
        if len(past) < min_names:
            continue
        fwd, trunc = _forward_return_with_delisting(closes, t, horizon)
        truncated_total += trunc
        q = pd.qcut(past.rank(method="first"), n_quantiles, labels=False)
        top = fwd[q[q == n_quantiles - 1].index].mean()
        bot = fwd[q[q == 0].index].mean()
        rows.append({"date": closes.index[t], "winners": top, "losers": bot, "spread": top - bot,
                     "n_names": len(past)})
    hist = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()
    require_n(len(hist), 24, "cross_sectional_momentum")
    spread = hist["spread"].to_numpy()
    lags = default_hac_lags(len(spread))
    se = newey_west_se(spread, lags)
    periods_per_year = 252 / horizon
    mean = float(spread.mean())
    est = [
        make_estimate("mean_spread_per_period", mean, se, len(spread) - 1, confidence),
        make_estimate("annualised_spread", mean * periods_per_year, se * periods_per_year, len(spread) - 1,
                      confidence),
    ]
    hist["cum_spread"] = (1 + hist["spread"]).cumprod() - 1
    return ResearchResult(
        module="momentum.cross_sectional",
        question="Do past winners outperform past losers over the next period?",
        data_source=data_source,
        assumptions=[f"Rank on return t-{lookback} to t-{skip}; hold {horizon} sessions; {n_quantiles} quantiles",
                     "Equal weights; universe is names with a price on the formation date",
                     f"Newey-West standard error with {lags} lags", "No transaction costs"],
        inputs={"lookback": lookback, "skip": skip, "horizon": horizon, "n_quantiles": n_quantiles,
                "start": str(hist.index.min()), "end": str(hist.index.max()),
                "universe_size_median": float(hist["n_names"].median())},
        n_obs=len(hist),
        estimates=est,
        diagnostics={"share_positive": float((spread > 0).mean()), "worst_period": float(spread.min()),
                     "best_period": float(spread.max()), "names_closed_at_last_price": truncated_total},
        history=hist,
        limitations=["Gross of costs; momentum turnover is high, so see M7 for net results",
                     "Names that delist are closed at their last price; vendor delisting returns are not applied",
                     "Survivorship bias returns if the input universe omits delisted names"],
        confidence=confidence,
    )
