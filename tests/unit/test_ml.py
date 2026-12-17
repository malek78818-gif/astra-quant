"""ML engine tests on labelled synthetic panels with planted (or absent) signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from astra.ml import (
    BaseRate,
    Calibrator,
    PurgedWalkForward,
    expected_calibration_error,
    forward_targets,
    walk_forward_ml,
)
from astra.ml.models import build

SRC = "synthetic:unit-test"


def test_forward_targets_by_hand() -> None:
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"A": np.arange(100.0, 110.0)}, index=idx)
    open_ = close - 0.5
    low = close - 1.0
    t = forward_targets(open_, close, low, horizons=(2,), threshold=0.01, adverse=0.005)
    row = t.loc[("A", idx[3])]
    assert row["fwd_ret_2"] == pytest.approx(close["A"].iloc[5] / open_["A"].iloc[4] - 1)
    assert row["up_2"] == 1.0 and row["exceed_2"] == 1.0
    assert row["label_end_2"] == idx[5]
    worst = min(low["A"].iloc[4], low["A"].iloc[5])
    assert row["adverse_2"] == float(worst / open_["A"].iloc[4] - 1 <= -0.005)
    assert np.isnan(t.loc[("A", idx[8]), "fwd_ret_2"])  # not enough future: no label, never a guess


def test_purged_walk_forward() -> None:
    dates = pd.Series(np.repeat(pd.bdate_range("2020-01-01", periods=300), 3))
    end = dates + pd.tseries.offsets.BDay(20)
    folds = list(PurgedWalkForward(min_train_sessions=100, test_sessions=50, embargo=5).split(dates, end))
    assert len(folds) == 4
    for f in folds:
        assert (end.iloc[f.train] < f.test_start).all()  # no training label overlaps the test block
        assert dates.iloc[f.train].max() < f.test_start - pd.tseries.offsets.BDay(4)
        assert f.purged > 0
    starts = [f.test_start for f in folds]
    assert starts == sorted(starts)


def panel(
    signal: float, n_days: int = 700, n_sym: int = 30, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    idx = pd.MultiIndex.from_product([[f"S{i}" for i in range(n_sym)], dates], names=["symbol", "session_date"])
    x = pd.DataFrame({"f_signal": rng.normal(size=len(idx)), "f_noise1": rng.normal(size=len(idx)),
                      "f_noise2": rng.normal(size=len(idx))}, index=idx)
    logit = signal * x["f_signal"]
    y = pd.Series((rng.random(len(idx)) < 1 / (1 + np.exp(-logit))).astype(float), index=idx, name="up_5")
    end = pd.Series(idx.get_level_values("session_date") + pd.tseries.offsets.BDay(5), index=idx)
    return x, y, end


CV = PurgedWalkForward(min_train_sessions=400, test_sessions=100)


def test_models_beat_baseline_with_planted_signal_and_rank_it_first() -> None:
    x, y, end = panel(1.0)
    rep = walk_forward_ml(x, y, end, task="classification", data_source=SRC, models=("logistic", "xgboost"),
                          horizon=5, cv=CV)
    assert rep.metrics.loc["logistic", "auc"] > 0.65
    c = rep.comparisons.set_index("model")
    assert c.loc["logistic", "p_value_better"] < 0.01 and c.loc["ensemble", "p_value_better"] < 0.01
    top = rep.importance.sort_values("importance", ascending=False).groupby("model").head(1)
    assert set(top["feature"]) == {"f_signal"}
    assert rep.metrics.loc["logistic", "ece"] < 0.05
    assert not rep.warnings


def test_no_signal_is_reported_as_no_edge() -> None:
    x, y, end = panel(0.0, seed=1)
    rep = walk_forward_ml(x, y, end, task="classification", data_source=SRC, models=("logistic", "gbm"),
                          horizon=5, cv=CV, importance_repeats=0)
    assert (rep.comparisons["p_value_better"] > 0.01).all()
    assert abs(rep.metrics.loc["logistic", "auc"] - 0.5) < 0.03
    assert any("No model beat the baseline" in w for w in rep.warnings)


def test_regression_ic_and_baselines() -> None:
    x, _, end = panel(0.0, seed=2)
    rng = np.random.default_rng(3)
    y = pd.Series(0.01 * x["f_signal"] + rng.normal(0, 0.02, len(x)), index=x.index, name="fwd_ret_5")
    rep = walk_forward_ml(x, y, end, task="regression", data_source=SRC, models=("ridge", "random_forest"),
                          horizon=5, cv=CV, importance_repeats=0)
    assert rep.metrics.loc["ridge", "ic_mean"] > 0.3 and rep.metrics.loc["ridge", "ic_t"] > 5
    assert {"train_mean", "zero"} <= set(rep.metrics.index)
    assert rep.comparisons.set_index("model").loc["ridge", "p_value_better"] < 0.01


def test_calibration_fixes_overconfident_probabilities() -> None:
    rng = np.random.default_rng(4)
    true_p = rng.uniform(0.3, 0.7, 20000)
    y = (rng.random(20000) < true_p).astype(float)
    raw = np.clip(0.5 + 2.0 * (true_p - 0.5), 0.01, 0.99)  # overconfident
    cal = Calibrator().fit(raw[:10000], y[:10000])
    assert expected_calibration_error(cal.transform(raw[10000:]), y[10000:]) < 0.5 * expected_calibration_error(
        raw[10000:], y[10000:])
    platt = Calibrator("platt").fit(raw[:10000], y[:10000])
    assert expected_calibration_error(platt.transform(raw[10000:]), y[10000:]) < expected_calibration_error(
        raw[10000:], y[10000:])


def test_model_zoo_builds_and_baseline() -> None:
    xx = pd.DataFrame({"a": np.arange(10.0)})
    yy = np.array([0, 1] * 5, dtype=float)
    for name in ("logistic", "random_forest", "gbm", "xgboost"):
        build(name, "classification").fit(xx, yy)
    for name in ("ridge", "random_forest", "gbm", "xgboost"):
        build(name, "regression").fit(xx, yy)
    assert BaseRate().fit(xx, yy).predict_proba(xx)[0, 1] == 0.5
    with pytest.raises(ValueError):
        build("magic", "classification")
