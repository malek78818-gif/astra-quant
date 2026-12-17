"""Implied volatility. A price outside no-arbitrage bounds gets no volatility and a reason, never a guess."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

from astra.options.pricing import Dividend, Right, bsm_price, crr_price

VOL_LO, VOL_HI = 1e-4, 5.0


@dataclass(frozen=True)
class IVResult:
    vol: float
    reason: str = ""

    @property
    def ok(self) -> bool:
        return math.isfinite(self.vol)


def implied_vol(price: float, s: float, k: float, t: float, r: float, right: Right, *, q: float = 0.0,
                dividends: tuple[Dividend, ...] = (), american: bool = False, steps: int = 200,
                tol: float = 1e-8) -> IVResult:
    """Solve for the volatility that reproduces ``price`` with Brent's method on [1e-4, 5]."""
    if not all(math.isfinite(x) for x in (price, s, k, t)) or price <= 0:
        return IVResult(math.nan, "non-positive or missing price")
    if t <= 0:
        return IVResult(math.nan, "expired")

    if american and right == "C" and q <= 0 and not dividends:
        american = False  # never optimal to exercise a call early without dividends: use the exact BSM value

    def model(v: float) -> float:
        if american or dividends:
            return crr_price(s, k, t, r, v, right, q=q, dividends=dividends, american=american, steps=steps)
        return float(bsm_price(s, k, t, r, q, v, right))

    use_tree = american or bool(dividends)
    # A CRR tree needs vol > |r - q| sqrt(dt) to keep probabilities in (0, 1).
    vol_lo = max(VOL_LO, 1.5 * abs(r - q) * math.sqrt(t / steps) + 1e-4) if use_tree else VOL_LO
    lo, hi = model(vol_lo), model(VOL_HI)
    if price < lo - 1e-10:
        return IVResult(math.nan, "price below the zero-volatility value (intrinsic or forward bound)")
    if price > hi:
        return IVResult(math.nan, "price above the maximum-volatility value")
    if price - lo <= 1e-10:
        return IVResult(math.nan, "price at the lower bound; volatility not identified")
    v = brentq(lambda x: model(x) - price, vol_lo, VOL_HI, xtol=tol, maxiter=200)
    return IVResult(float(v))
