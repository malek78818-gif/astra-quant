"""Statistical research engine. Every study returns a :class:`ResearchResult`."""

from astra.research.bayesian import bayesian_hit_rate, bayesian_mean_return
from astra.research.cointegration import engle_granger, johansen, pairs_study
from astra.research.factors import fama_macbeth, time_series_factor_model
from astra.research.mean_reversion import half_life, mean_reversion_study, variance_ratio
from astra.research.momentum import cross_sectional_momentum, time_series_momentum
from astra.research.multiple_testing import benjamini_hochberg, holm
from astra.research.regimes import markov_regimes
from astra.research.regression import logit, ols
from astra.research.result import Estimate, ResearchResult
from astra.research.volatility import garch_study

__all__ = [
    "Estimate", "ResearchResult", "bayesian_hit_rate", "bayesian_mean_return", "benjamini_hochberg",
    "cross_sectional_momentum", "engle_granger", "fama_macbeth", "garch_study", "half_life", "holm", "johansen",
    "logit", "markov_regimes", "mean_reversion_study", "ols", "pairs_study", "time_series_factor_model",
    "time_series_momentum", "variance_ratio",
]
