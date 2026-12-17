"""Value at risk and expected shortfall (losses are positive numbers), and VaR backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from astra.research.result import require_n


def historical_var(returns: pd.Series, level: float = 0.99) -> tuple[float, float]:
    r = returns.dropna().to_numpy()
    require_n(len(r), 100, "historical_var")
    q = np.quantile(r, 1 - level)
    return float(-q), float(-r[r <= q].mean())


def parametric_var(returns: pd.Series, level: float = 0.99, cornish_fisher: bool = False) -> tuple[float, float]:
    """Normal VaR/ES from the sample mean and volatility; with ``cornish_fisher`` the quantile is adjusted for
    skew and excess kurtosis (ES then uses the adjusted quantile with the normal tail shape, an approximation)."""
    r = returns.dropna().to_numpy()
    require_n(len(r), 30, "parametric_var")
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(1 - level)
    if cornish_fisher:
        s, k = stats.skew(r), stats.kurtosis(r)
        z = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    var = -(mu + z * sd)
    es = -(mu - sd * stats.norm.pdf(stats.norm.ppf(1 - level)) / (1 - level))
    if cornish_fisher:
        es = max(es, var)
    return float(var), float(es)


def filtered_historical_var(returns: pd.Series, level: float = 0.99) -> tuple[float, float, float]:
    """Filtered historical simulation: GARCH(1,1)-standardised residuals rescaled by the one-day-ahead
    volatility forecast. Returns (VaR, ES, forecast daily volatility)."""
    from arch import arch_model

    r = returns.dropna() * 100
    require_n(len(r), 250, "filtered_historical_var")
    res = arch_model(r, mean="constant", vol="garch", p=1, q=1, dist="t").fit(disp="off")
    z = (np.asarray(res.resid) / np.asarray(res.conditional_volatility))
    z = z[np.isfinite(z)]
    f = res.forecast(horizon=1, reindex=False)
    sigma = float(np.sqrt(float(f.variance.to_numpy()[-1, 0])))
    mu = float(res.params["mu"])
    sims = (mu + sigma * z) / 100
    q = np.quantile(sims, 1 - level)
    return float(-q), float(-sims[sims <= q].mean()), sigma / 100


def kupiec_pof(exceptions: int, n: int, level: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures likelihood-ratio test. Returns (LR statistic, p-value)."""
    p = 1 - level
    x = exceptions
    if n <= 0:
        raise ValueError("n must be positive")
    phat = x / n

    def ll(prob: float) -> float:
        a = (n - x) * np.log(1 - prob) if prob < 1 else (0.0 if x == n else -np.inf)
        b = x * np.log(prob) if prob > 0 else (0.0 if x == 0 else -np.inf)
        return float(a + b)

    lr = -2 * (ll(p) - ll(phat))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) test that VaR exceptions do not cluster. Returns (LR, p-value)."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def term(cnt: int, prob: float) -> float:
        return cnt * np.log(prob) if cnt > 0 else 0.0

    l0 = term(n00 + n10, 1 - p) + term(n01 + n11, p)
    l1 = term(n00, 1 - p01) + term(n01, p01) + term(n10, 1 - p11) + term(n11, p11)
    lr = -2 * (l0 - l1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def rolling_var_backtest(returns: pd.Series, *, window: int = 500, level: float = 0.99,
                         method: str = "historical") -> pd.DataFrame:
    """One-day-ahead VaR from the trailing ``window`` returns, compared with the next day's return."""
    r = returns.dropna()
    rows = []
    for i in range(window, len(r)):
        hist = r.iloc[i - window : i]
        var = historical_var(hist, level)[0] if method == "historical" else parametric_var(hist, level)[0]
        rows.append({"date": r.index[i], "var": var, "ret": float(r.iloc[i]), "hit": bool(r.iloc[i] < -var)})
    return pd.DataFrame(rows).set_index("date")
