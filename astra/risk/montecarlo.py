"""Monte Carlo portfolio risk from historical joint returns (stationary block bootstrap) or a multivariate normal
with Ledoit-Wolf shrinkage covariance. Simulated paths are labelled as simulations, never as data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from astra.research.result import require_n


@dataclass
class SimulationResult:
    method: str
    horizon: int
    n_paths: int
    pnl: np.ndarray  # simulated portfolio returns over the horizon
    var: dict[float, float]
    es: dict[float, float]
    prob_loss_over: dict[float, float]
    label: str = "simulated"


def _summarise(method: str, horizon: int, pnl: np.ndarray, levels: tuple[float, ...],
               loss_thresholds: tuple[float, ...]) -> SimulationResult:
    var, es = {}, {}
    for lv in levels:
        q = np.quantile(pnl, 1 - lv)
        var[lv], es[lv] = float(-q), float(-pnl[pnl <= q].mean())
    pl = {x: float((pnl <= -x).mean()) for x in loss_thresholds}
    return SimulationResult(method, horizon, len(pnl), pnl, var, es, pl)


def bootstrap_portfolio(returns: pd.DataFrame, weights: pd.Series, *, horizon: int = 21, n_paths: int = 10_000,
                        block: int = 5, seed: int = 0, levels: tuple[float, ...] = (0.95, 0.99),
                        loss_thresholds: tuple[float, ...] = (0.05, 0.10, 0.20)) -> SimulationResult:
    """Stationary bootstrap (Politis and Romano) of whole cross-sectional days, keeping correlations and
    volatility clustering within blocks. Weights are held constant over the horizon."""
    r = returns[weights.index].dropna()
    require_n(len(r), 250, "bootstrap_portfolio")
    port = r.to_numpy() @ weights.to_numpy()
    rng = np.random.default_rng(seed)
    n = len(port)
    idx = np.empty((n_paths, horizon), dtype=int)
    idx[:, 0] = rng.integers(0, n, n_paths)
    for t in range(1, horizon):
        restart = rng.random(n_paths) < 1 / block
        idx[:, t] = np.where(restart, rng.integers(0, n, n_paths), (idx[:, t - 1] + 1) % n)
    paths = np.prod(1 + port[idx], axis=1) - 1
    return _summarise("stationary_bootstrap", horizon, paths, levels, loss_thresholds)


def normal_portfolio(returns: pd.DataFrame, weights: pd.Series, *, horizon: int = 21, n_paths: int = 10_000,
                     seed: int = 0, levels: tuple[float, ...] = (0.95, 0.99),
                     loss_thresholds: tuple[float, ...] = (0.05, 0.10, 0.20)) -> SimulationResult:
    r = returns[weights.index].dropna()
    require_n(len(r), 60, "normal_portfolio")
    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    mu = r.mean().to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mu, cov, size=(n_paths, horizon))
    paths = np.prod(1 + draws @ weights.to_numpy(), axis=1) - 1
    return _summarise("normal_ledoit_wolf", horizon, paths, levels, loss_thresholds)
