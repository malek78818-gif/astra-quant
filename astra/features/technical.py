"""Technical features. Each function maps one security's bars (sorted by date) to a Series on the same index.

Formulas:
* EMA: alpha = 2 / (n + 1), seeded with the first value (pandas ``ewm(adjust=False)``).
* Wilder smoothing (RSI, ATR, ADX): alpha = 1 / n, seeded with the simple mean of the first n values.
* RSI = 100 - 100 / (1 + avg_gain / avg_loss).
* ATR uses true range = max(high - low, |high - prev_close|, |low - prev_close|); reported as ATR / close.
* ADX: +DM/-DM directional movement, Wilder-smoothed, DX = 100 |DI+ - DI-| / (DI+ + DI-), ADX = Wilder(DX).
* MACD = EMA12 - EMA26, signal = EMA9(MACD), reported divided by close (scale-invariant).
* Bollinger %B = (close - lower) / (upper - lower) and bandwidth = (upper - lower) / middle, 20 sessions, 2 sd.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.features.registry import FeatureSpec, register


def wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing seeded with the simple average of the first n non-NaN values."""
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    valid = np.where(~np.isnan(vals))[0]
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    start = valid[0]
    seed_end = start + n  # requires contiguous values after first valid
    if np.isnan(vals[start:seed_end]).any():
        return pd.Series(out, index=x.index)
    out[seed_end - 1] = vals[start:seed_end].mean()
    for i in range(seed_end, len(vals)):
        v = vals[i]
        out[i] = out[i - 1] if np.isnan(v) else out[i - 1] + (v - out[i - 1]) / n
    return pd.Series(out, index=x.index)


def ema(x: pd.Series, n: int) -> pd.Series:
    out = x.ewm(span=n, adjust=False, min_periods=n).mean()
    return out


def sma_ratio(g: pd.DataFrame, n: int) -> pd.Series:
    return g["close"] / g["close"].rolling(n, min_periods=n).mean() - 1.0


def ema_ratio(g: pd.DataFrame, n: int) -> pd.Series:
    return g["close"] / ema(g["close"], n) - 1.0


def rsi(g: pd.DataFrame, n: int = 14) -> pd.Series:
    d = g["close"].diff()
    gain = wilder(d.clip(lower=0), n)
    loss = wilder((-d).clip(lower=0), n)
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def true_range(g: pd.DataFrame) -> pd.Series:
    pc = g["close"].shift(1)
    tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.where(pc.notna())


def atr_pct(g: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(g), n) / g["close"]


def adx(g: pd.DataFrame, n: int = 14) -> pd.Series:
    up = g["high"].diff()
    down = -g["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    tr = wilder(true_range(g), n)
    di_p = 100 * wilder(plus_dm, n) / tr
    di_m = 100 * wilder(minus_dm, n) / tr
    dx = 100 * (di_p - di_m).abs() / (di_p + di_m)
    return wilder(dx, n)


def macd_hist(g: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    m = ema(g["close"], fast) - ema(g["close"], slow)
    s = m.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return (m - s) / g["close"]


def macd_line(g: pd.DataFrame, fast: int = 12, slow: int = 26) -> pd.Series:
    return (ema(g["close"], fast) - ema(g["close"], slow)) / g["close"]


def bollinger_pctb(g: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    mid = g["close"].rolling(n, min_periods=n).mean()
    sd = g["close"].rolling(n, min_periods=n).std(ddof=0)
    return (g["close"] - (mid - k * sd)) / (2 * k * sd)


def bollinger_width(g: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    mid = g["close"].rolling(n, min_periods=n).mean()
    sd = g["close"].rolling(n, min_periods=n).std(ddof=0)
    return 2 * k * sd / mid


def volume_trend(g: pd.DataFrame, short: int = 5, long: int = 50) -> pd.Series:
    return g["volume"].rolling(short, min_periods=short).mean() / g["volume"].rolling(long, min_periods=long).mean()


def momentum(g: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.Series:
    """Return from t-lookback to t-skip (the classic 12-1 momentum skips the most recent month)."""
    return g["close"].shift(skip) / g["close"].shift(lookback) - 1.0


def relative_strength(g: pd.DataFrame, n: int = 63) -> pd.Series:
    """n-session return of the security minus that of the benchmark (column ``bench_close``)."""
    return g["close"].pct_change(n, fill_method=None) - g["bench_close"].pct_change(n, fill_method=None)


OHLC = ("open", "high", "low", "close")
for n in (20, 50, 200):
    register(FeatureSpec(f"sma_ratio_{n}", "technical", sma_ratio, ("close",), n, params={"n": n},
                         description=f"close / SMA{n} - 1"))
for n in (12, 26):
    register(FeatureSpec(f"ema_ratio_{n}", "technical", ema_ratio, ("close",), n, params={"n": n},
                         description=f"close / EMA{n} - 1"))
register(FeatureSpec("rsi_14", "technical", rsi, ("close",), 15, params={"n": 14}, description="Wilder RSI(14)"))
register(FeatureSpec("atr_pct_14", "technical", atr_pct, OHLC, 15, params={"n": 14}, description="ATR(14)/close"))
register(FeatureSpec("adx_14", "technical", adx, OHLC, 28, params={"n": 14}, description="Wilder ADX(14)"))
register(FeatureSpec("macd_line", "technical", macd_line, ("close",), 26, description="(EMA12-EMA26)/close"))
register(FeatureSpec("macd_hist", "technical", macd_hist, ("close",), 34, description="MACD histogram / close"))
register(FeatureSpec("bb_pctb_20", "technical", bollinger_pctb, ("close",), 20, params={"n": 20},
                     description="Bollinger %B (20, 2sd)"))
register(FeatureSpec("bb_width_20", "technical", bollinger_width, ("close",), 20, params={"n": 20},
                     description="Bollinger bandwidth (20, 2sd)"))
register(FeatureSpec("volume_trend_5_50", "technical", volume_trend, ("volume",), 50,
                     description="5-session / 50-session average volume"))
register(FeatureSpec("mom_12_1", "technical", momentum, ("close",), 253, params={"lookback": 252, "skip": 21},
                     description="Return from t-252 to t-21"))
register(FeatureSpec("mom_3m", "technical", momentum, ("close",), 64, params={"lookback": 63, "skip": 0},
                     description="63-session return"))
register(FeatureSpec("rel_strength_63", "technical", relative_strength, ("close", "bench_close"), 64,
                     params={"n": 63}, needs_benchmark=True, description="63-session return minus benchmark's"))
