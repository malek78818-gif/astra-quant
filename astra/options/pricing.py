"""Option pricing: Black-Scholes-Merton with a continuous dividend yield, and a Cox-Ross-Rubinstein tree for
American exercise with discrete cash dividends (escrowed-dividend model).

Conventions: time in years (ACT/365), rates and yields continuously compounded, volatility annualised.
Greeks are per unit of the underlying (one share), before the contract multiplier. Vega and rho are per 1.00
change (divide by 100 for one point); theta is per year (divide by 365 for one calendar day).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

Right = Literal["C", "P"]
FloatArr = NDArray[np.float64]


@dataclass(frozen=True)
class Dividend:
    """A cash dividend of ``amount`` per share going ex in ``t`` years. Only announced dividends (known at the
    valuation time) belong here; anything else is an assumption and must be labelled as such by the caller."""

    t: float
    amount: float


def _sign(right: Right) -> int:
    if right not in ("C", "P"):
        raise ValueError(f"right must be 'C' or 'P', got {right!r}")
    return 1 if right == "C" else -1


def _d1d2(s: FloatArr, k: FloatArr, t: FloatArr, r: FloatArr, q: FloatArr, v: FloatArr) -> tuple[FloatArr, FloatArr]:
    sq = v * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * v * v) * t) / sq
    return d1, d1 - sq


def _arrs(*xs: ArrayLike) -> list[FloatArr]:
    return [np.asarray(x, dtype=float) for x in np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])]


def bsm_price(s: ArrayLike, k: ArrayLike, t: ArrayLike, r: ArrayLike, q: ArrayLike, vol: ArrayLike,
              right: Right) -> FloatArr:
    """European price. At t <= 0 returns intrinsic value."""
    s_, k_, t_, r_, q_, v_ = _arrs(s, k, t, r, q, vol)
    shape = s_.shape
    s_, k_, t_, r_, q_, v_ = (np.atleast_1d(x) for x in (s_, k_, t_, r_, q_, v_))
    w = _sign(right)
    out = np.maximum(w * (s_ - k_), 0.0)
    live = t_ > 0
    if live.any():
        d1, d2 = _d1d2(s_[live], k_[live], t_[live], r_[live], q_[live], v_[live])
        out[live] = w * (s_[live] * np.exp(-q_[live] * t_[live]) * norm.cdf(w * d1)
                         - k_[live] * np.exp(-r_[live] * t_[live]) * norm.cdf(w * d2))
    return out.reshape(shape)


def bsm_greeks(s: ArrayLike, k: ArrayLike, t: ArrayLike, r: ArrayLike, q: ArrayLike, vol: ArrayLike,
               right: Right) -> dict[str, FloatArr]:
    """Analytic European greeks: delta, gamma, vega, theta (per year), rho, and vanna/vomma for surface work."""
    s_, k_, t_, r_, q_, v_ = _arrs(s, k, t, r, q, vol)
    w = _sign(right)
    d1, d2 = _d1d2(s_, k_, t_, r_, q_, v_)
    dq, dr = np.exp(-q_ * t_), np.exp(-r_ * t_)
    pdf = norm.pdf(d1)
    sqt = np.sqrt(t_)
    delta = w * dq * norm.cdf(w * d1)
    gamma = dq * pdf / (s_ * v_ * sqt)
    vega = s_ * dq * pdf * sqt
    theta = (-s_ * dq * pdf * v_ / (2 * sqt) - w * r_ * k_ * dr * norm.cdf(w * d2)
             + w * q_ * s_ * dq * norm.cdf(w * d1))
    rho = w * k_ * t_ * dr * norm.cdf(w * d2)
    vanna = -dq * pdf * d2 / v_
    vomma = vega * d1 * d2 / v_
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho, "vanna": vanna,
            "vomma": vomma}


def _pv_dividends(divs: tuple[Dividend, ...], t_from: float, t_to: float, r: float) -> float:
    return float(sum(d.amount * np.exp(-r * (d.t - t_from)) for d in divs if t_from < d.t <= t_to))


def crr_price(s: float, k: float, t: float, r: float, vol: float, right: Right, *, q: float = 0.0,
              dividends: tuple[Dividend, ...] = (), american: bool = True, steps: int = 500) -> float:
    """Cox-Ross-Rubinstein binomial price.

    Discrete dividends use the escrowed model: the tree runs on S minus the present value of dividends paid
    before expiry, and the dividends still to come are added back at each node when testing early exercise.
    """
    w = _sign(right)
    if t <= 0:
        return max(w * (s - k), 0.0)
    if vol <= 0:
        raise ValueError("volatility must be positive")
    dt = t / steps
    u = np.exp(vol * np.sqrt(dt))
    d = 1 / u
    a = np.exp((r - q) * dt)
    p = (a - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("tree is unstable for these inputs; increase steps")
    disc = np.exp(-r * dt)
    s_star = s - _pv_dividends(dividends, 0.0, t, r)
    j = np.arange(steps + 1)
    st = s_star * u ** (steps - 2 * j)
    val = np.maximum(w * (st - k), 0.0)
    for i in range(steps - 1, -1, -1):
        val = disc * (p * val[:-1] + (1 - p) * val[1:])
        if american:
            ti = i * dt
            node = s_star * u ** (i - 2 * np.arange(i + 1)) + _pv_dividends(dividends, ti, t, r)
            val = np.maximum(val, w * (node - k))
    return float(val[0])


def crr_greeks(s: float, k: float, t: float, r: float, vol: float, right: Right, *, q: float = 0.0,
               dividends: tuple[Dividend, ...] = (), american: bool = True, steps: int = 500) -> dict[str, float]:
    """Finite-difference greeks on the tree (central differences; theta by shortening the time to expiry)."""

    def f(s_: float = s, t_: float = t, r_: float = r, v_: float = vol) -> float:
        shifted = tuple(Dividend(dv.t - (t - t_), dv.amount) for dv in dividends)
        return crr_price(s_, k, t_, r_, v_, right, q=q, dividends=shifted, american=american, steps=steps)

    hs, hv, hr = s * 0.01, 0.01, 0.0005
    ht = min(1 / 365, t / 2)
    p0 = f()
    up, dn = f(s_=s + hs), f(s_=s - hs)
    return {
        "price": p0,
        "delta": (up - dn) / (2 * hs),
        "gamma": (up - 2 * p0 + dn) / hs**2,
        "vega": (f(v_=vol + hv) - f(v_=vol - hv)) / (2 * hv),
        "theta": (f(t_=t - ht) - p0) / ht,
        "rho": (f(r_=r + hr) - f(r_=r - hr)) / (2 * hr),
    }
