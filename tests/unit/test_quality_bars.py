"""Each test plants one known defect and asserts the engine reports it, flags the row and keeps the data."""

import numpy as np
import pandas as pd
import pytest

from astra.config.settings import QualityConfig
from astra.core.types import QualityFlag, Severity
from astra.data.quality import QualityEngine
from tests.conftest import make_bars

ENGINE = QualityEngine(QualityConfig())


def rules(report):
    return {i.rule for i in report.issues}


def flagged(report, bit):
    return report.data.index[(report.data["quality_flags"] & int(bit)) != 0].tolist()


def test_clean_series_has_no_issues(bars):
    rep = ENGINE.run("daily_bars", bars)
    assert rep.issues == [] and rep.passed
    assert (rep.data["quality_flags"] == 0).all()


def test_rows_are_never_dropped_or_modified(bars):
    df = bars.copy()
    df.loc[10, "high"] = df.loc[10, "low"] * 0.5  # OHLC defect
    df = pd.concat([df, df.iloc[[20]]], ignore_index=True)  # duplicate
    rep = ENGINE.run("daily_bars", df)
    assert len(rep.data) == len(df)
    pd.testing.assert_frame_equal(rep.data.drop(columns="quality_flags"), df.reset_index(drop=True),
                                  check_dtype=False)


def test_duplicate_timestamps(bars):
    df = pd.concat([bars, bars.iloc[[5]].assign(close=bars.loc[5, "close"] * 1.001)], ignore_index=True)
    rep = ENGINE.run("daily_bars", df)
    dup = [i for i in rep.issues if i.rule == "duplicate_timestamp"]
    assert len(dup) == 1 and dup[0].severity is Severity.CRITICAL and not dup[0].details["identical"]
    assert sorted(flagged(rep, QualityFlag.DUPLICATE_TIMESTAMP)) == [5, len(df) - 1]


def test_missing_sessions_reported_and_not_filled(bars):
    df = bars.drop(index=[30, 31]).reset_index(drop=True)
    rep = ENGINE.run("daily_bars", df)
    miss = [i for i in rep.issues if i.rule == "missing_sessions"]
    assert len(miss) == 1 and miss[0].n_rows == 2
    assert miss[0].details["missing"] == [str(bars.loc[30, "session_date"].date()),
                                          str(bars.loc[31, "session_date"].date())]
    assert len(rep.data) == len(df)
    assert flagged(rep, QualityFlag.MISSING_SESSION_AFTER) == [29]


def test_large_gap_is_critical(bars):
    df = bars.drop(index=range(30, 45)).reset_index(drop=True)
    miss = [i for i in ENGINE.run("daily_bars", df).issues if i.rule == "missing_sessions"]
    assert miss[0].severity is Severity.CRITICAL


def test_non_session_date(bars):
    df = bars.copy()
    df.loc[3, "session_date"] = pd.Timestamp("2024-01-06")  # a Saturday
    rep = ENGINE.run("daily_bars", df)
    assert "non_session_date" in rules(rep)
    assert flagged(rep, QualityFlag.NON_SESSION_DATE) == [3]


def test_ohlc_inconsistency(bars):
    df = bars.copy()
    df.loc[12, "high"] = df.loc[12, "close"] * 0.99
    rep = ENGINE.run("daily_bars", df)
    assert flagged(rep, QualityFlag.OHLC_INCONSISTENT) == [12]
    assert not rep.passed


def test_non_positive_price_and_negative_volume(bars):
    df = bars.copy()
    df.loc[40, ["open", "low"]] = [0.0, 0.0]
    df.loc[41, "volume"] = -5
    rep = ENGINE.run("daily_bars", df)
    assert 40 in flagged(rep, QualityFlag.NON_POSITIVE_PRICE)
    assert flagged(rep, QualityFlag.NEGATIVE_VOLUME) == [41]


def test_missing_values_left_empty(bars):
    df = bars.copy()
    df.loc[8, "close"] = np.nan
    rep = ENGINE.run("daily_bars", df)
    assert "missing_value" in rules(rep)
    assert np.isnan(rep.data.loc[8, "close"])


def test_stale_prices(bars):
    df = bars.copy()
    for c in ("open", "high", "low", "close"):
        df.loc[50:55, c] = df.loc[50, c]
    df.loc[51:55, "volume"] = 0
    rep = ENGINE.run("daily_bars", df)
    stale = [i for i in rep.issues if i.rule == "stale_price"]
    assert len(stale) == 1 and stale[0].n_rows == 6
    assert flagged(rep, QualityFlag.STALE_PRICE) == list(range(50, 56))


def test_short_flat_run_is_not_stale(bars):
    df = bars.copy()
    for c in ("open", "high", "low", "close"):
        df.loc[50:52, c] = df.loc[50, c]
    assert "stale_price" not in rules(ENGINE.run("daily_bars", df))


def _apply_jump(df, i, mult):
    out = df.copy()
    for c in ("open", "high", "low", "close"):
        out.loc[i:, c] = out.loc[i:, c] * mult
    return out


def test_abnormal_return(bars):
    df = _apply_jump(bars, 60, 1.6)  # +47% log return, not a split ratio
    rep = ENGINE.run("daily_bars", df)
    ab = [i for i in rep.issues if i.rule == "abnormal_return"]
    assert len(ab) == 1 and ab[0].start == df.loc[60, "session_date"]
    assert flagged(rep, QualityFlag.ABNORMAL_RETURN) == [60]


def test_unrecorded_split_detected(bars):
    df = _apply_jump(bars, 70, 0.5)  # looks like a 2:1 split with no corporate action
    rep = ENGINE.run("daily_bars", df)
    sp = [i for i in rep.issues if i.rule == "unexplained_split_like_move"]
    assert len(sp) == 1 and sp[0].details["matched_ratio"] == 2.0 and sp[0].severity is Severity.CRITICAL


def test_recorded_split_with_consistent_adjustment_passes(bars):
    df = _apply_jump(bars, 70, 0.5)
    ex = df.loc[70, "session_date"]
    adj = df["close"].where(df.index >= 70, df["close"] * 0.5)
    df["adj_close"] = adj
    ca = pd.DataFrame({"symbol": ["TEST"], "action_type": ["split"], "ex_date": [ex], "ratio": [2.0],
                       "amount": [np.nan]})
    rep = ENGINE.run("daily_bars", df, corporate_actions=ca)
    assert rep.issues == []


def test_adjustment_factor_change_without_action(bars):
    df = bars.copy()
    df["adj_close"] = df["close"].where(df.index >= 90, df["close"] * 0.97)
    rep = ENGINE.run("daily_bars", df)
    adj = [i for i in rep.issues if i.rule == "adjustment_inconsistent"]
    assert len(adj) == 1 and "no corporate action" in adj[0].message
    assert flagged(rep, QualityFlag.ADJUSTMENT_INCONSISTENT) == [90]


def test_split_recorded_but_wrong_adjustment(bars):
    df = _apply_jump(bars, 70, 0.5)
    df["adj_close"] = df["close"]  # vendor forgot to adjust history
    ca = pd.DataFrame({"symbol": ["TEST"], "action_type": ["split"], "ex_date": [df.loc[70, "session_date"]],
                       "ratio": [2.0], "amount": [np.nan]})
    rep = ENGINE.run("daily_bars", df, corporate_actions=ca)
    assert "adjustment_inconsistent" in rules(rep)


def test_dividend_adjustment_consistent(bars):
    df = bars.copy()
    i, d = 100, 1.25
    prev = df.loc[i - 1, "close"]
    factor = (prev - d) / prev
    df["adj_close"] = df["close"].where(df.index >= i, df["close"] * factor)
    ca = pd.DataFrame({"symbol": ["TEST"], "action_type": ["dividend"], "ex_date": [df.loc[i, "session_date"]],
                       "ratio": [np.nan], "amount": [d]})
    assert ENGINE.run("daily_bars", df, corporate_actions=ca).issues == []
    # A dividend recorded but a factor 10x too large must be caught.
    df["adj_close"] = df["close"].where(df.index >= i, df["close"] * (1 - 10 * (1 - factor)))
    assert "adjustment_inconsistent" in rules(ENGINE.run("daily_bars", df, corporate_actions=ca))


def test_multiple_symbols_checked_independently():
    a = make_bars("AAA", seed=1)
    b = make_bars("BBB", seed=2).drop(index=[10]).reset_index(drop=True)
    rep = ENGINE.run("daily_bars", pd.concat([a, b], ignore_index=True))
    miss = [i for i in rep.issues if i.rule == "missing_sessions"]
    assert [m.symbol for m in miss] == ["BBB"]


@pytest.mark.parametrize("n", [3, 8])
def test_stale_threshold_is_configurable(bars, n):
    df = bars.copy()
    for c in ("open", "high", "low", "close"):
        df.loc[50:54, c] = df.loc[50, c]  # run of 5
    eng = QualityEngine(QualityConfig(stale_run_length=n))
    assert ("stale_price" in rules(eng.run("daily_bars", df))) == (n <= 5)
