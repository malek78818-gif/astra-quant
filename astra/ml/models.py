"""Model zoo and baselines. Every model is a scikit-learn compatible estimator built from a name and params."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

Task = Literal["classification", "regression"]

SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "logistic": {"logisticregression__C": [0.01, 0.1, 1.0]},
    "ridge": {"ridge__alpha": [1.0, 10.0, 100.0]},
    "random_forest": {"max_depth": [3, 5, 8], "min_samples_leaf": [50, 200]},
    "gbm": {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]},
    "xgboost": {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300]},
}


def build(name: str, task: Task, params: dict[str, Any] | None = None, seed: int = 0) -> Any:
    p = dict(params or {})
    if name in ("logistic", "ridge"):
        if task == "classification":
            m: Any = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000))
        else:
            m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge())
        return m.set_params(**{k: v for k, v in p.items() if "__" in k})
    if name == "random_forest":
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        base: dict[str, Any] = {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 100, "n_jobs": -1,
                                "random_state": seed}
        return make_pipeline(SimpleImputer(), cls(**(base | p)))
    if name == "gbm":
        cls2 = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
        return cls2(**({"max_depth": 3, "learning_rate": 0.05, "max_iter": 200, "random_state": seed} | p))
    if name == "xgboost":
        cls3 = XGBClassifier if task == "classification" else XGBRegressor
        base = {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8,
                "colsample_bytree": 0.8, "random_state": seed, "n_jobs": 2, "verbosity": 0}
        return cls3(**(base | p))
    raise ValueError(f"unknown model {name!r}")


def set_search_params(model: Any, params: dict[str, Any]) -> Any:
    if isinstance(model, Pipeline) and not any("__" in k for k in params):
        last = model.steps[-1][0]
        params = {f"{last}__{k}": v for k, v in params.items()}
    return model.set_params(**params)


class BaseRate(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts the training event rate for every row."""

    def fit(self, x: Any, y: NDArray[np.float64]) -> BaseRate:
        self.p_ = float(np.mean(y))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, x: Any) -> NDArray[np.float64]:
        n = len(x)
        return np.column_stack([np.full(n, 1 - self.p_), np.full(n, self.p_)])

    def predict(self, x: Any) -> NDArray[np.float64]:
        return (self.predict_proba(x)[:, 1] > 0.5).astype(float)


class TrainMean(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts the training mean for every row (``zero=True`` predicts zero)."""

    def __init__(self, zero: bool = False) -> None:
        self.zero = zero

    def fit(self, x: Any, y: NDArray[np.float64]) -> TrainMean:
        self.mu_ = 0.0 if self.zero else float(np.mean(y))
        return self

    def predict(self, x: Any) -> NDArray[np.float64]:
        return np.full(len(x), self.mu_)
