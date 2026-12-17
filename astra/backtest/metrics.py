"""Performance metrics, the probabilistic Sharpe ratio and the deflated Sharpe ratio."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER_GAMMA = 0.5772156649015329


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def max_drawdown_duration(equity: pd.Series) -> int:
    """Longest run of sessions spent below a previous peak."""
    under = (equity < equity.cummax()).to_numpy()
    best = run = 0
    for u in under:
        run = run + 1 if u else 0
        best = max(best, run)
    return best


def probabilistic_sharpe(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark_sr) given skew and kurtosis (Bailey and Lopez de Prado, 2012)."""
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` unskilled strategies (False Strategy Theorem)."""
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_trial_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(returns: pd.Series, n_trials: int, var_trial_sr: float) -> float:
    """PSR against the Sharpe ratio expected from the best of ``n_trials`` skill-less trials (per period)."""
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, var_trial_sr))


def performance(equity: pd.Series, trades: pd.DataFrame | None = None, *, benchmark: pd.Series | None = None,
                risk_free_annual: float = 0.0, weights: pd.DataFrame | None = None) -> dict[str, Any]:
    """Standard metrics from a daily equity curve. Trade statistics count each closing fill as one trade."""
    eq = equity.dropna()
    r = eq.pct_change().dropna()
    years = len(r) / ANN
    rf = (1 + risk_free_annual) ** (1 / ANN) - 1
    ex = r - rf
    vol = float(r.std(ddof=1) * np.sqrt(ANN)) if len(r) > 1 else float("nan")
    down = ex[ex < 0]
    dd = drawdown(eq)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 and eq.iloc[0] > 0 else float("nan")
    q05 = float(r.quantile(0.05)) if len(r) else float("nan")
    out: dict[str, Any] = {
        "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "sessions": len(r),
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
        "cagr": cagr,
        "volatility": vol,
        "sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(ANN)) if len(r) > 1 and ex.std() > 0 else float("nan"),
        "sortino": float(ex.mean() * ANN / (np.sqrt((down**2).sum() / len(ex)) * np.sqrt(ANN)))
        if len(down) else float("nan"),
        "max_drawdown": float(dd.min()),
        "max_drawdown_duration": max_drawdown_duration(eq),
        "calmar": float(cagr / -dd.min()) if dd.min() < 0 else float("nan"),
        "var_95_daily": -q05,
        "expected_shortfall_95_daily": float(-r[r <= q05].mean()) if len(r) else float("nan"),
        "skew": float(stats.skew(r)) if len(r) > 2 else float("nan"),
        "excess_kurtosis": float(stats.kurtosis(r)) if len(r) > 3 else float("nan"),
        "best_day": float(r.max()) if len(r) else float("nan"),
        "worst_day": float(r.min()) if len(r) else float("nan"),
        "share_positive_days": float((r > 0).mean()) if len(r) else float("nan"),
        "probabilistic_sharpe": probabilistic_sharpe(ex),
    }
    if trades is not None and not trades.empty:
        closing = trades[trades["closing"]]
        wins = closing.loc[closing["realized_pnl"] > 0, "realized_pnl"]
        losses = closing.loc[closing["realized_pnl"] < 0, "realized_pnl"]
        avg_eq = float(eq.mean())
        out |= {
            "n_trades": len(closing),
            "win_rate": float(len(wins) / len(closing)) if len(closing) else float("nan"),
            "avg_win": float(wins.mean()) if len(wins) else float("nan"),
            "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
            "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("nan"),
            "turnover_annual": float(trades["notional"].sum() / avg_eq / years / 2) if years > 0 else float("nan"),
            "total_costs": float((trades["commission"] + trades["fees"] + trades["slippage_cost"]).sum()),
            "costs_pct_of_avg_equity_annual": float(
                (trades["commission"] + trades["fees"] + trades["slippage_cost"]).sum() / avg_eq / years)
            if years > 0 else float("nan"),
        }
    if weights is not None and not weights.empty:
        out["avg_gross_exposure"] = float(weights.abs().sum(axis=1).mean())
        out["avg_net_exposure"] = float(weights.sum(axis=1).mean())
        out["share_sessions_invested"] = float((weights.abs().sum(axis=1) > 1e-9).mean())
    if benchmark is not None:
        b = benchmark.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        if len(b) > 20:
            beta = float(np.cov(rr, b, ddof=1)[0, 1] / b.var(ddof=1))
            active = rr - b
            out |= {
                "beta": beta,
                "alpha_annual": float((rr.mean() - beta * b.mean()) * ANN),
                "correlation": float(rr.corr(b)),
                "tracking_error": float(active.std(ddof=1) * np.sqrt(ANN)),
                "information_ratio": float(active.mean() / active.std(ddof=1) * np.sqrt(ANN))
                if active.std() > 0 else float("nan"),
                "benchmark_total_return": float(np.prod(1 + b.to_numpy()) - 1),
            }
    return out
