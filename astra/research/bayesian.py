"""Conjugate Bayesian estimates. Priors are explicit inputs and are reported with every result."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from astra.research.result import Estimate, ResearchResult, clean_series, require_n


def bayesian_mean_return(
    returns: pd.Series,
    *,
    data_source: str,
    prior_mean: float = 0.0,
    prior_strength: float = 1.0,
    prior_shape: float = 1e-3,
    prior_scale: float = 1e-8,
    periods_per_year: int = 252,
    confidence: float = 0.95,
) -> ResearchResult:
    """Normal-Inverse-Gamma model: mu | s2 ~ N(prior_mean, s2 / prior_strength), s2 ~ IG(shape, scale).

    ``prior_strength`` is a count of pseudo-observations at ``prior_mean``; a sceptical analyst can set it to a
    year of sessions (252) to demand strong evidence before believing a non-zero mean.
    """
    x = clean_series(returns, "returns").to_numpy()
    n = len(x)
    require_n(n, 20, "bayesian_mean_return")
    xbar = float(x.mean())
    ss = float(((x - xbar) ** 2).sum())
    kn = prior_strength + n
    mn = (prior_strength * prior_mean + n * xbar) / kn
    an = prior_shape + n / 2
    bn = prior_scale + 0.5 * ss + prior_strength * n * (xbar - prior_mean) ** 2 / (2 * kn)
    scale = float(np.sqrt(bn / (an * kn)))
    post = stats.t(df=2 * an, loc=mn, scale=scale)
    lo, hi = post.ppf(0.5 - confidence / 2), post.ppf(0.5 + confidence / 2)
    p_pos = float(post.sf(0.0))
    pred = stats.t(df=2 * an, loc=mn, scale=float(np.sqrt(bn * (kn + 1) / (an * kn))))
    ann = periods_per_year
    return ResearchResult(
        module="bayesian.mean_return",
        question="What is the expected return per period, and how likely is it to be positive?",
        data_source=data_source,
        assumptions=["Independent, normally distributed returns with constant mean and variance",
                     f"Prior: mean {prior_mean}, strength {prior_strength} pseudo-observations, "
                     f"IG({prior_shape}, {prior_scale}) on the variance"],
        inputs={"series": returns.name, "start": str(returns.dropna().index.min()),
                "end": str(returns.dropna().index.max()), "prior_mean": prior_mean,
                "prior_strength": prior_strength, "prior_shape": prior_shape, "prior_scale": prior_scale},
        n_obs=n,
        estimates=[
            Estimate("posterior_mean", float(mn), scale, float(lo), float(hi), None, "credible interval"),
            Estimate("posterior_mean_annualised", float(mn * ann), scale * ann, float(lo * ann), float(hi * ann)),
            Estimate("prob_mean_positive", p_pos, note="posterior probability"),
            Estimate("predictive_prob_next_positive", float(pred.sf(0.0)), note="posterior predictive"),
        ],
        diagnostics={"sample_mean": xbar, "posterior_df": float(2 * an), "shrinkage_weight_on_prior":
                     float(prior_strength / kn)},
        limitations=["Fat tails and volatility clustering violate the normal model; intervals are too narrow",
                     "Results depend on the prior, which is reported above"],
        confidence=confidence,
    )


def bayesian_hit_rate(
    successes: int, trials: int, *, data_source: str, prior_a: float = 1.0, prior_b: float = 1.0,
    benchmark: float = 0.5, confidence: float = 0.95,
) -> ResearchResult:
    """Beta-Binomial posterior for a win rate, and the probability that it beats ``benchmark``."""
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    require_n(trials, 10, "bayesian_hit_rate")
    post = stats.beta(prior_a + successes, prior_b + trials - successes)
    return ResearchResult(
        module="bayesian.hit_rate",
        question=f"What is the win rate, and how likely is it above {benchmark}?",
        data_source=data_source,
        assumptions=["Independent trials with a constant success probability",
                     f"Beta({prior_a}, {prior_b}) prior"],
        inputs={"successes": successes, "trials": trials, "benchmark": benchmark},
        n_obs=trials,
        estimates=[
            Estimate("posterior_mean", float(post.mean()), float(post.std()), float(post.ppf(0.5 - confidence / 2)),
                     float(post.ppf(0.5 + confidence / 2)), None, "credible interval"),
            Estimate("prob_above_benchmark", float(post.sf(benchmark))),
        ],
        limitations=["Win rate ignores the size of wins and losses"],
        confidence=confidence,
    )
