"""Probability calibration and its diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class Calibrator:
    """Isotonic (default) or Platt calibration fitted on a held-out slice that follows the training data."""

    method: str = "isotonic"

    def fit(self, p: NDArray[np.float64], y: NDArray[np.float64]) -> Calibrator:
        if self.method == "isotonic":
            self.model_: IsotonicRegression | LogisticRegression = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        else:
            self.model_ = LogisticRegression().fit(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
                                                   .reshape(-1, 1), y)
        return self

    def transform(self, p: NDArray[np.float64]) -> NDArray[np.float64]:
        if isinstance(self.model_, IsotonicRegression):
            return np.asarray(self.model_.predict(p), dtype=float)
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return np.asarray(self.model_.predict_proba(z)[:, 1], dtype=float)


def reliability(p: NDArray[np.float64], y: NDArray[np.float64], bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "mean_pred": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return pd.DataFrame(rows)


def expected_calibration_error(p: NDArray[np.float64], y: NDArray[np.float64], bins: int = 10) -> float:
    t = reliability(p, y, bins)
    return float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum()) if len(t) else float("nan")
