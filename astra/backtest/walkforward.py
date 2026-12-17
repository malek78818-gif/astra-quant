"""Walk-forward optimisation and sensitivity analysis.

Parameters are chosen on each training window by net-of-cost Sharpe and then run, unchanged, on the following
test window. Only the test windows make up the reported out-of-sample record. The deflated Sharpe ratio corrects
the out-of-sample Sharpe for the number of parameter sets tried.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from astra.backtest.costs import CostModel
from astra.backtest.data import MarketData
from astra.backtest.engine import BacktestConfig, BacktestResult, Strategy, run_backtest
from astra.backtest.metrics import ANN, deflated_sharpe, performance

StrategyFactory = Callable[..., Strategy]


def grid(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(space)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(space[k] for k in keys))]


def _sharpe(res: BacktestResult) -> float:
    r = res.returns.iloc[1:]
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ANN)) if len(r) > 2 and r.std() > 0 else float("nan")


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame  # per fold: windows, chosen params, in-sample and out-of-sample Sharpe
    oos_equity: pd.Series
    oos_returns: pd.Series
    metrics: dict[str, Any]
    n_trials: int
    trial_sharpes: pd.DataFrame  # in-sample Sharpe of every parameter set in every fold


def walk_forward(factory: StrategyFactory, space: Mapping[str, Sequence[Any]], data: MarketData,
                 config: BacktestConfig, *, train: int, test: int, first_start: int = 0) -> WalkForwardResult:
    """Rolling walk-forward. ``train`` and ``test`` are session counts; folds step by ``test``."""
    params_list = grid(space)
    rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    oos_parts: list[pd.Series] = []
    capital = config.initial_capital
    t = first_start
    while t + train + test <= len(data.sessions):
        tr_s, tr_e, te_s, te_e = t, t + train - 1, t + train, t + train + test - 1
        scores = []
        for p in params_list:
            sr = _sharpe(run_backtest(factory(**p), data, config, start=tr_s, end=tr_e))
            scores.append(sr)
            trial_rows.append({"fold": len(rows), **p, "is_sharpe": sr})
        valid = [i for i, s in enumerate(scores) if np.isfinite(s)]
        if not valid:
            t += test
            continue
        best = max(valid, key=lambda i: scores[i])
        res = run_backtest(factory(**params_list[best]), data, replace(config, initial_capital=capital),
                           start=te_s, end=te_e)
        capital = float(res.equity.iloc[-1])
        oos_parts.append(res.returns)
        ss = data.sessions
        rows.append({
            "fold": len(rows), "train_start": ss[tr_s].date(), "train_end": ss[tr_e].date(),
            "test_start": ss[te_s].date(), "test_end": ss[te_e].date(),
            **{f"param_{k}": v for k, v in params_list[best].items()},
            "is_sharpe": scores[best], "oos_sharpe": _sharpe(res),
        })
        t += test
    if not oos_parts:
        raise ValueError("no complete walk-forward fold fits in the data")
    oos = pd.concat(oos_parts)
    eq = config.initial_capital * (1 + oos).cumprod()
    trials = pd.DataFrame(trial_rows)
    var_sr = float(trials.groupby("fold")["is_sharpe"].var(ddof=1).mean() / ANN)  # per-period units
    m = performance(eq)
    m["deflated_sharpe"] = deflated_sharpe(oos, len(params_list), var_sr if np.isfinite(var_sr) else 0.0)
    m["n_parameter_sets"] = len(params_list)
    folds = pd.DataFrame(rows)
    m["is_minus_oos_sharpe_mean"] = float((folds["is_sharpe"] - folds["oos_sharpe"]).mean())
    return WalkForwardResult(folds, eq, oos, m, len(params_list), trials)


def parameter_sensitivity(factory: StrategyFactory, space: Mapping[str, Sequence[Any]], data: MarketData,
                          config: BacktestConfig, **window: Any) -> pd.DataFrame:
    """Full-period metrics for every parameter set. A robust strategy shows a plateau, not a lone peak."""
    rows = []
    for p in grid(space):
        res = run_backtest(factory(**p), data, config, **window)
        perf = performance(res.equity, res.trades, weights=res.weights)
        rows.append({**p, **{k: perf.get(k) for k in ("cagr", "sharpe", "max_drawdown", "turnover_annual",
                                                       "total_costs")}})
    return pd.DataFrame(rows)


def cost_sensitivity(strategy: Strategy, data: MarketData, config: BacktestConfig,
                     multipliers: Sequence[float] = (0.0, 1.0, 2.0, 3.0), **window: Any) -> pd.DataFrame:
    rows = []
    for k in multipliers:
        cm: CostModel = config.costs.scaled(k)
        res = run_backtest(strategy, data, replace(config, costs=cm), **window)
        perf = performance(res.equity, res.trades)
        rows.append({"cost_multiplier": k, "cagr": perf["cagr"], "sharpe": perf["sharpe"],
                     "total_costs": perf.get("total_costs", 0.0)})
    return pd.DataFrame(rows)


def delay_sensitivity(strategy: Strategy, data: MarketData, config: BacktestConfig,
                      delays: Sequence[int] = (1, 2, 5), **window: Any) -> pd.DataFrame:
    """Performance when fills happen 1, 2 or 5 sessions after the decision. A sharp drop means the edge
    depends on execution speed the backtest may not achieve."""
    rows = []
    for dly in delays:
        res = run_backtest(strategy, data, replace(config, delay=dly), **window)
        perf = performance(res.equity, res.trades)
        rows.append({"delay": dly, "cagr": perf["cagr"], "sharpe": perf["sharpe"]})
    return pd.DataFrame(rows)
