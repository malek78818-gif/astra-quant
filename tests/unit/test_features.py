"""Feature tests: point-in-time property, declared lookbacks, and checks against independent implementations."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from astra.features import REGISTRY, FeatureEngine
from astra.features import technical as T
from tests.conftest import make_bars


@pytest.fixture(scope="module")
def panel():
    a = make_bars("AAA", start="2022-01-03", end="2024-06-28", seed=1)
    b = make_bars("BBB", start="2022-01-03", end="2024-06-28", seed=2)
    return pd.concat([a, b], ignore_index=True)


@pytest.fixture(scope="module")
def bench(panel):
    m = make_bars("BENCH", start="2022-01-03", end="2024-06-28", seed=3)
    return m.set_index("session_date")["close"]


@pytest.fixture(scope="module")
def features(panel, bench):
    return FeatureEngine().compute(panel, bench)


def test_every_feature_is_point_in_time(panel, bench, features):
    """Changing anything after date T must not change any feature value at or before T."""
    cut = pd.Timestamp("2023-09-01")
    rng = np.random.default_rng(0)
    p2 = panel.copy()
    later = p2["session_date"] > cut
    shock = rng.uniform(0.5, 1.5, later.sum())
    for c in ("open", "high", "low", "close"):
        p2.loc[later, c] *= shock
    p2.loc[later, "volume"] *= rng.uniform(0.1, 10, later.sum())
    b2 = bench.copy()
    b2[b2.index > cut] *= 1.3
    f2 = FeatureEngine().compute(p2, b2)
    idx = features.index.get_level_values("session_date") <= cut
    pd.testing.assert_frame_equal(features[idx], f2[idx])


def test_features_are_scale_invariant(panel, bench, features):
    """Back-adjustment rescales history; technical and statistical features must not change."""
    p2 = panel.copy()
    for c in ("open", "high", "low", "close"):
        p2[c] *= 0.37
    p2["volume"] /= 0.37
    f2 = FeatureEngine().compute(p2, bench * 2.0)
    pd.testing.assert_frame_equal(features, f2, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_declared_lookback_matches_first_valid_value(features, name):
    s = features.xs("AAA", level="symbol")[name]
    first = int(np.argmax(s.notna().to_numpy()))
    assert s.notna().any() and first == REGISTRY[name].lookback - 1


def _naive_wilder(x, n):
    out = [np.nan] * len(x)
    vals = list(x)
    start = next(i for i, v in enumerate(vals) if not np.isnan(v))
    avg = sum(vals[start:start + n]) / n
    out[start + n - 1] = avg
    for i in range(start + n, len(vals)):
        avg = (avg * (n - 1) + vals[i]) / n
        out[i] = avg
    return np.array(out)


def test_rsi_matches_naive_wilder(panel):
    g = panel[panel.symbol == "AAA"].reset_index(drop=True)
    c = g["close"].to_numpy()
    d = np.r_[np.nan, np.diff(c)]
    ag = _naive_wilder(np.where(np.isnan(d), np.nan, np.maximum(d, 0)), 14)
    al = _naive_wilder(np.where(np.isnan(d), np.nan, np.maximum(-d, 0)), 14)
    expected = 100 - 100 / (1 + ag / al)
    np.testing.assert_allclose(T.rsi(g, 14).to_numpy(), expected, rtol=1e-10, equal_nan=True)


def test_atr_and_adx_match_naive(panel):
    g = panel[panel.symbol == "AAA"].reset_index(drop=True)
    h, low, c = g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
    tr = np.full(len(g), np.nan)
    pdm = np.full(len(g), np.nan)
    mdm = np.full(len(g), np.nan)
    for i in range(1, len(g)):
        tr[i] = max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1]))
        up, dn = h[i] - h[i - 1], low[i - 1] - low[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0
    atr = _naive_wilder(tr, 14)
    np.testing.assert_allclose(T.atr_pct(g, 14).to_numpy(), atr / c, rtol=1e-10, equal_nan=True)
    dip = 100 * _naive_wilder(pdm, 14) / atr
    dim = 100 * _naive_wilder(mdm, 14) / atr
    dx = 100 * np.abs(dip - dim) / (dip + dim)
    np.testing.assert_allclose(T.adx(g, 14).to_numpy(), _naive_wilder(dx, 14), rtol=1e-10, equal_nan=True)


def test_ema_macd_bollinger_match_naive(panel):
    g = panel[panel.symbol == "AAA"].reset_index(drop=True)
    c = g["close"].to_numpy()

    def naive_ema(x, n):
        a, out, e = 2 / (n + 1), np.full(len(x), np.nan), None
        for i, v in enumerate(x):
            e = v if e is None else a * v + (1 - a) * e
            if i >= n - 1:
                out[i] = e
        return out

    np.testing.assert_allclose(T.ema(g["close"], 12).to_numpy(), naive_ema(c, 12), rtol=1e-12, equal_nan=True)
    m = naive_ema(c, 12) - naive_ema(c, 26)
    np.testing.assert_allclose(T.macd_line(g).to_numpy(), m / c, rtol=1e-10, equal_nan=True)
    i = 100
    w = c[i - 19:i + 1]
    pctb = (c[i] - (w.mean() - 2 * w.std())) / (4 * w.std())
    assert T.bollinger_pctb(g).iloc[i] == pytest.approx(pctb, rel=1e-10)


def test_statistical_features_match_scipy(panel, bench, features):
    g = panel[panel.symbol == "AAA"].reset_index(drop=True)
    r = np.diff(np.log(g["close"].to_numpy()))
    i = 300  # row index; window of returns ending at row i
    win = r[i - 63:i]
    f = features.xs("AAA", level="symbol").reset_index(drop=True)
    assert f.loc[i, "skew_63"] == pytest.approx(stats.skew(win, bias=False), rel=1e-8)
    assert f.loc[i, "kurt_63"] == pytest.approx(stats.kurtosis(win, bias=False), rel=1e-8)
    assert f.loc[i, "rvol_21"] == pytest.approx(r[i - 21:i].std(ddof=1) * np.sqrt(252), rel=1e-10)
    b = np.diff(np.log(bench.reindex(g["session_date"]).to_numpy()))
    slope = np.polyfit(b[i - 126:i], r[i - 126:i], 1)[0]
    assert f.loc[i, "beta_126"] == pytest.approx(slope, rel=1e-8)
    assert f.loc[i, "autocorr_63"] == pytest.approx(np.corrcoef(r[i - 63:i], r[i - 64:i - 1])[0, 1], rel=1e-8)


def test_lag_shifts_values(panel):
    from dataclasses import replace

    spec = replace(REGISTRY["ret_1d"], name="ret_1d_lag1", lag=1)
    f = FeatureEngine([REGISTRY["ret_1d"], spec]).compute(panel)
    a = f.xs("AAA", level="symbol")
    pd.testing.assert_series_equal(a["ret_1d_lag1"], a["ret_1d"].shift(1), check_names=False)


def test_benchmark_features_nan_without_benchmark(panel):
    f = FeatureEngine([REGISTRY["beta_126"]]).compute(panel)
    assert f["beta_126"].isna().all()


def test_cache_round_trip(panel, tmp_path):
    eng = FeatureEngine([REGISTRY["rsi_14"]], cache_dir=tmp_path)
    a = eng.compute(panel)
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    pd.testing.assert_frame_equal(a, eng.compute(panel))
