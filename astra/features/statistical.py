"""Statistical features on log returns. All windows are trailing and include the current row only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.features.registry import FeatureSpec, register

ANN = 252


def log_ret(g: pd.DataFrame) -> pd.Series:
    return pd.Series(np.log(g["close"]), index=g.index).diff()


def rolling_return(g: pd.DataFrame, n: int) -> pd.Series:
    return g["close"].pct_change(n, fill_method=None)


def zscore_price(g: pd.DataFrame, n: int = 20) -> pd.Series:
    c = g["close"]
    return (c - c.rolling(n, min_periods=n).mean()) / c.rolling(n, min_periods=n).std(ddof=1)


def realized_vol(g: pd.DataFrame, n: int = 21) -> pd.Series:
    out: pd.Series = log_ret(g).rolling(n, min_periods=n).std(ddof=1) * np.sqrt(ANN)
    return out


def vol_ratio(g: pd.DataFrame, short: int = 21, long: int = 126) -> pd.Series:
    r = log_ret(g)
    return r.rolling(short, min_periods=short).std() / r.rolling(long, min_periods=long).std()


def rolling_skew(g: pd.DataFrame, n: int = 63) -> pd.Series:
    return log_ret(g).rolling(n, min_periods=n).skew()


def rolling_kurt(g: pd.DataFrame, n: int = 63) -> pd.Series:
    """Excess kurtosis (pandas' bias-corrected estimator)."""
    return log_ret(g).rolling(n, min_periods=n).kurt()


def autocorr(g: pd.DataFrame, n: int = 63, lag: int = 1) -> pd.Series:
    r = log_ret(g)
    return r.rolling(n, min_periods=n).corr(r.shift(lag))


def bench_corr(g: pd.DataFrame, n: int = 63) -> pd.Series:
    r, b = log_ret(g), pd.Series(np.log(g["bench_close"]), index=g.index).diff()
    return r.rolling(n, min_periods=n).corr(b)


def bench_beta(g: pd.DataFrame, n: int = 126) -> pd.Series:
    """OLS slope of security log returns on benchmark log returns over the trailing window."""
    r, b = log_ret(g), pd.Series(np.log(g["bench_close"]), index=g.index).diff()
    out: pd.Series = r.rolling(n, min_periods=n).cov(b) / b.rolling(n, min_periods=n).var()
    return out


def drawdown(g: pd.DataFrame, n: int = 252) -> pd.Series:
    c = g["close"]
    return c / c.rolling(n, min_periods=1).max() - 1.0


for n in (1, 5, 21, 63):
    register(FeatureSpec(f"ret_{n}d", "statistical", rolling_return, ("close",), n + 1, params={"n": n},
                         description=f"{n}-session simple return"))
register(FeatureSpec("zscore_20", "statistical", zscore_price, ("close",), 20, params={"n": 20},
                     description="(close - mean20) / sd20"))
for n in (21, 63):
    register(FeatureSpec(f"rvol_{n}", "statistical", realized_vol, ("close",), n + 1, params={"n": n},
                         description=f"annualised {n}-session realised volatility"))
register(FeatureSpec("vol_ratio_21_126", "statistical", vol_ratio, ("close",), 127,
                     description="21-session vol / 126-session vol"))
register(FeatureSpec("skew_63", "statistical", rolling_skew, ("close",), 64, params={"n": 63},
                     description="63-session skewness of log returns"))
register(FeatureSpec("kurt_63", "statistical", rolling_kurt, ("close",), 64, params={"n": 63},
                     description="63-session excess kurtosis of log returns"))
register(FeatureSpec("autocorr_63", "statistical", autocorr, ("close",), 65, params={"n": 63, "lag": 1},
                     description="63-session lag-1 autocorrelation of log returns"))
register(FeatureSpec("bench_corr_63", "statistical", bench_corr, ("close", "bench_close"), 64,
                     params={"n": 63}, needs_benchmark=True, description="63-session correlation with benchmark"))
register(FeatureSpec("beta_126", "statistical", bench_beta, ("close", "bench_close"), 127, params={"n": 126},
                     needs_benchmark=True, description="126-session beta to benchmark"))
register(FeatureSpec("drawdown_252", "statistical", drawdown, ("close",), 1, params={"n": 252},
                     description="close / trailing 252-session high - 1"))
