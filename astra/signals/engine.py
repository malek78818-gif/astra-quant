"""Signal engine. Combines model probabilities with weights estimated from their out-of-sample record, reports
the empirical distribution of outcomes that followed similar combined forecasts, and returns NO SIGNAL whenever
the evidence is not good enough. A signal is a research view, not an order.

Only history whose outcome was known at the decision time (``label_end`` before the signal date) is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize, stats

from astra.research.result import newey_west_se

Direction = Literal["BULLISH", "BEARISH", "NO_SIGNAL"]


@dataclass(frozen=True)
class SignalPolicy:
    min_history_dates: int = 250
    max_p_value: float = 0.05  # combined forecast must beat the base rate out of sample at this level
    min_edge: float = 0.03  # |p - 0.5|
    min_agreement: float = 0.66  # weight share of sources on the signal's side
    bucket_halfwidth: float = 0.05
    min_bucket_obs: int = 100
    round_trip_cost: float = 0.002  # expected return in the signal's direction must exceed this
    require_regime_validation: bool = True
    horizon: int = 5


@dataclass
class Signal:
    symbol: str
    date: pd.Timestamp
    direction: Direction
    reasons: list[str]
    prob_up: float | None = None
    weights: dict[str, float] = field(default_factory=dict)
    agreement: float | None = None
    dispersion: float | None = None
    return_quantiles: dict[str, float] = field(default_factory=dict)
    expected_return: float | None = None
    hit_rate_ci: tuple[float, float] | None = None
    bucket_obs: int = 0
    oos_p_value: float | None = None
    regime: str | None = None
    history_dates: int = 0
    note: str = "Research view from historical model performance. Not an order and not a forecast guarantee."

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out: np.ndarray = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return out


def fit_weights(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Simplex weights that minimise out-of-sample log loss of the weighted average probability."""
    k = probs.shape[1]
    if k == 1:
        return np.ones(1)
    res = optimize.minimize(lambda w: _logloss(probs @ w, y).mean(), np.full(k, 1 / k), method="SLSQP",
                            bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = np.clip(res.x, 0, 1)
    return np.asarray(w / w.sum(), dtype=float)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


class SignalEngine:
    """``history``: one row per (symbol, session_date) with OOS probabilities in ``sources`` columns, the binary
    outcome ``y``, the forward return ``fwd_ret``, ``label_end`` and optionally ``regime``."""

    def __init__(self, history: pd.DataFrame, sources: list[str], policy: SignalPolicy | None = None) -> None:
        self.h = history.copy()
        self.h["session_date"] = pd.to_datetime(self.h["session_date"])
        self.h["label_end"] = pd.to_datetime(self.h["label_end"])
        self.sources = sources
        self.policy = policy or SignalPolicy()

    def _known(self, as_of: pd.Timestamp) -> pd.DataFrame:
        return self.h[self.h["label_end"] < as_of].dropna(subset=[*self.sources, "y", "fwd_ret"])

    def _skill_p(self, hist: pd.DataFrame, combined: np.ndarray) -> float:
        rate = float(hist["y"].mean())
        diff = _logloss(combined, hist["y"].to_numpy()) - _logloss(np.full(len(hist), rate), hist["y"].to_numpy())
        per_date = pd.Series(diff).groupby(hist["session_date"].to_numpy()).mean()
        se = newey_west_se(per_date.to_numpy(), max(self.policy.horizon - 1, 1))
        return float(stats.norm.cdf(per_date.mean() / se)) if se > 0 else 1.0

    def signal(self, symbol: str, as_of: pd.Timestamp | str, current: dict[str, float],
               regime: str | None = None) -> Signal:
        pol = self.policy
        t = pd.Timestamp(as_of)
        hist = self._known(t)
        n_dates = hist["session_date"].nunique()
        sig = Signal(symbol, t, "NO_SIGNAL", [], regime=regime, history_dates=int(n_dates))
        if n_dates < pol.min_history_dates:
            sig.reasons.append(f"insufficient out-of-sample history ({n_dates} dates < {pol.min_history_dates})")
            return sig
        missing = [s for s in self.sources if s not in current or not np.isfinite(current[s])]
        if missing:
            sig.reasons.append(f"missing current forecasts from {missing}")
            return sig
        probs = hist[self.sources].to_numpy(dtype=float)
        w = fit_weights(probs, hist["y"].to_numpy(dtype=float))
        sig.weights = dict(zip(self.sources, map(float, w), strict=True))
        combined_hist = probs @ w
        sig.oos_p_value = self._skill_p(hist, combined_hist)
        cur = np.array([current[s] for s in self.sources])
        p = float(cur @ w)
        sig.prob_up = p
        side = p > 0.5
        sig.agreement = float(w[(cur > 0.5) == side].sum())
        sig.dispersion = float(np.sqrt(np.cov(cur, aweights=w + 1e-12))) if len(cur) > 1 else 0.0
        lo, hi = p - pol.bucket_halfwidth, p + pol.bucket_halfwidth
        bucket = hist[(combined_hist >= lo) & (combined_hist <= hi)]
        sig.bucket_obs = len(bucket)
        if len(bucket):
            r = bucket["fwd_ret"].to_numpy(dtype=float)
            sig.return_quantiles = {f"q{int(q * 100):02d}": float(np.quantile(r, q))
                                    for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
            sig.expected_return = float(r.mean())
            sig.hit_rate_ci = _wilson(int((bucket["y"] == 1).sum()), len(bucket))
        reasons = []
        if sig.oos_p_value >= pol.max_p_value:
            reasons.append(f"combined forecast not better than the base rate out of sample (p={sig.oos_p_value:.3f})")
        if abs(p - 0.5) < pol.min_edge:
            reasons.append(f"edge too small (|p - 0.5| = {abs(p - 0.5):.3f} < {pol.min_edge})")
        if sig.agreement < pol.min_agreement:
            reasons.append(f"models disagree (agreement {sig.agreement:.2f} < {pol.min_agreement})")
        if sig.bucket_obs < pol.min_bucket_obs:
            reasons.append(f"too few past forecasts like this one ({sig.bucket_obs} < {pol.min_bucket_obs})")
        else:
            assert sig.hit_rate_ci is not None and sig.expected_return is not None
            if sig.hit_rate_ci[0] <= 0.5 <= sig.hit_rate_ci[1]:
                reasons.append("uncertain: the historical hit-rate interval includes 50%")
            signed = sig.expected_return if side else -sig.expected_return
            if signed <= pol.round_trip_cost:
                reasons.append(f"expected return {signed:.4f} does not cover costs of {pol.round_trip_cost}")
        if regime is not None and pol.require_regime_validation:
            if "regime" not in hist:
                reasons.append("no regime-specific validation available")
            else:
                in_reg = hist["regime"] == regime
                n_reg = int(hist.loc[in_reg, "session_date"].nunique())
                if n_reg < pol.min_history_dates // 4:
                    reasons.append(f"too little history in regime '{regime}' ({n_reg} dates)")
                elif self._skill_p(hist[in_reg], combined_hist[in_reg.to_numpy()]) >= pol.max_p_value:
                    reasons.append(f"forecast not validated in the current regime '{regime}'")
        sig.reasons = reasons
        if not reasons:
            sig.direction = "BULLISH" if side else "BEARISH"
        return sig
