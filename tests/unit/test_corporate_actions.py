import numpy as np
import pandas as pd
import pytest

from astra.data.corporate_actions import apply_adjustment, compute_factors
from astra.data.quality import QualityEngine
from tests.conftest import make_bars


def _split_series(i=70, ratio=2.0):
    df = make_bars()
    for c in ("open", "high", "low", "close"):
        df.loc[i:, c] = df.loc[i:, c] / ratio
    df.loc[i:, "volume"] = df.loc[i:, "volume"] * ratio
    return df


def _ca(rows):
    return pd.DataFrame(rows, columns=["action_type", "ex_date", "ratio", "amount"])


def test_split_factors():
    df = _split_series()
    ex = df.loc[70, "session_date"]
    res = compute_factors(df, _ca([("split", ex, 2.0, np.nan)]))
    f = res.factors
    assert res.problems == []
    assert np.allclose(f.loc[:69, "price_factor"], 0.5) and np.allclose(f.loc[70:, "price_factor"], 1.0)
    assert np.allclose(f.loc[:69, "volume_factor"], 2.0)


def test_split_adjusted_series_is_continuous():
    df = _split_series()
    raw_ret = df["close"].iloc[70] / df["close"].iloc[69]
    ex = df.loc[70, "session_date"]
    adj = apply_adjustment(df, compute_factors(df, _ca([("split", ex, 2.0, np.nan)])).factors, "split")
    adj_ret = adj["adj_close"].iloc[70] / adj["adj_close"].iloc[69]
    assert raw_ret == pytest.approx(0.5 * adj_ret)  # the economic return is the raw one times the ratio
    assert adj_ret == pytest.approx(make_bars()["close"].iloc[70] / make_bars()["close"].iloc[69])


def test_dividend_factor_matches_crsp_convention():
    df = make_bars()
    ex, d = df.loc[100, "session_date"], 1.25
    c = df.loc[99, "close"]
    f = compute_factors(df, _ca([("dividend", ex, np.nan, d)])).factors
    assert np.allclose(f.loc[:99, "price_factor"], (c - d) / c)
    assert np.allclose(f.loc[100:, "price_factor"], 1.0)
    assert np.allclose(f["volume_factor"], 1.0)
    # 'split' mode ignores dividends
    adj = apply_adjustment(df, f, "split")
    assert np.allclose(adj["adj_close"], df["close"])


def test_actions_compound():
    df = _split_series(70, 2.0)
    ex_s, ex_d, d = df.loc[70, "session_date"], df.loc[100, "session_date"], 0.5
    c = df.loc[99, "close"]
    f = compute_factors(df, _ca([("split", ex_s, 2.0, np.nan), ("dividend", ex_d, np.nan, d)])).factors
    assert f.loc[10, "price_factor"] == pytest.approx(0.5 * (c - d) / c)
    assert f.loc[80, "price_factor"] == pytest.approx((c - d) / c)


def test_invalid_actions_reported_not_applied():
    df = make_bars()
    first = df.loc[0, "session_date"]
    res = compute_factors(df, _ca([
        ("split", df.loc[5, "session_date"], 0.0, np.nan),
        ("dividend", df.loc[6, "session_date"], np.nan, 1e6),
        ("dividend", first, np.nan, 1.0),
        ("spinoff", df.loc[7, "session_date"], np.nan, np.nan),
    ]))
    assert len(res.problems) == 4
    assert np.allclose(res.factors["price_factor"], 1.0)


def test_adjusted_output_passes_independent_dq_reconciliation():
    """Cross-check: factors from this module must satisfy the M1 data-quality adjustment rule."""
    df = _split_series(70, 2.0)
    actions = _ca([("split", df.loc[70, "session_date"], 2.0, np.nan),
                   ("dividend", df.loc[100, "session_date"], np.nan, 0.4)])
    adj = apply_adjustment(df, compute_factors(df, actions).factors, "total")
    check = df.assign(adj_close=adj["adj_close"])
    rep = QualityEngine().run("daily_bars", check, corporate_actions=actions.assign(symbol="TEST"))
    assert [i.rule for i in rep.issues] == []


def test_unknown_mode():
    df = make_bars()
    with pytest.raises(ValueError):
        apply_adjustment(df, compute_factors(df, _ca([])).factors, "forward")
