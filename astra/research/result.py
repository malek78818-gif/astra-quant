"""The common result type every research module returns.

A result always carries what was assumed, what went in, how many observations were used, each estimate with
its uncertainty, diagnostics, a history of the statistic over time where one exists, and the study's
limitations. ``data_source`` must say where the data came from (a snapshot id, a vendor batch, or an explicit
``synthetic:`` label) so that simulated inputs can never be presented as market evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from astra.core.errors import DataIntegrityError, InsufficientDataError


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    std_error: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    note: str = ""

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value is not None and self.p_value < alpha


@dataclass
class ResearchResult:
    module: str
    question: str
    data_source: str
    assumptions: list[str]
    inputs: dict[str, Any]
    n_obs: int
    estimates: list[Estimate]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    history: pd.DataFrame | None = None
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if not self.data_source.strip():
            raise DataIntegrityError("ResearchResult.data_source must name the data used")
        if self.data_source.startswith("synthetic") and "synthetic" not in self.module:
            self.warnings.append("Inputs are synthetic. Results are not evidence about any real market.")

    @property
    def is_synthetic(self) -> bool:
        return self.data_source.startswith("synthetic")

    def estimate(self, name: str) -> Estimate:
        for e in self.estimates:
            if e.name == name:
                return e
        raise KeyError(name)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([e.__dict__ for e in self.estimates]).set_index("name")

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "question": self.question,
            "data_source": self.data_source,
            "assumptions": self.assumptions,
            "inputs": self.inputs,
            "n_obs": self.n_obs,
            "confidence": self.confidence,
            "estimates": [e.__dict__ for e in self.estimates],
            "diagnostics": self.diagnostics,
            "limitations": self.limitations,
            "warnings": self.warnings,
        }


def require_n(n: int, minimum: int, what: str) -> None:
    if n < minimum:
        raise InsufficientDataError(f"{what}: {n} observations, at least {minimum} required")


def ci_from_t(value: float, se: float, df: float | None, confidence: float = 0.95) -> tuple[float, float]:
    q = stats.t.ppf(0.5 + confidence / 2, df) if df is not None else stats.norm.ppf(0.5 + confidence / 2)
    return float(value - q * se), float(value + q * se)


def make_estimate(
    name: str, value: float, se: float, df: float | None = None, confidence: float = 0.95, note: str = ""
) -> Estimate:
    """Estimate with a two-sided test of value == 0 and a t (or normal when df is None) interval."""
    if not np.isfinite(se) or se <= 0:
        return Estimate(name, float(value), None, None, None, None, note or "standard error undefined")
    t = value / se
    p = 2 * (stats.t.sf(abs(t), df) if df is not None else stats.norm.sf(abs(t)))
    lo, hi = ci_from_t(value, se, df, confidence)
    return Estimate(name, float(value), float(se), lo, hi, float(p), note)


def clean_series(s: pd.Series, name: str) -> pd.Series:
    """Drop missing values but refuse infinities, which point to a data problem rather than a gap."""
    arr = s.to_numpy(dtype=float)
    if np.isinf(arr).any():
        raise DataIntegrityError(f"{name} contains infinite values")
    return s.dropna().astype(float)


def newey_west_se(x: np.ndarray, lags: int) -> float:
    """HAC standard error of the mean of x with Bartlett weights."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    u = x - x.mean()
    s = float(u @ u) / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * float(u[k:] @ u[:-k]) / n
    return float(np.sqrt(max(s, 0.0) / n))


def default_hac_lags(n: int) -> int:
    """Newey-West (1994) rule of thumb: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))
