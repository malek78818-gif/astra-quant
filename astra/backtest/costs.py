"""Transaction-cost model. Every default is an assumption and is reported with each backtest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class CostModel:
    commission_per_share: float = 0.005
    min_commission: float = 1.0
    half_spread_bps: float = 5.0
    impact_coef: float = 1.0  # square-root law: impact = coef * daily_vol * sqrt(order / ADV)
    max_participation: float = 0.05  # largest share of 20-day dollar ADV one order may take
    borrow_bps_per_year: float = 50.0
    sec_fee_per_dollar_sold: float = 0.0

    def scaled(self, k: float) -> CostModel:
        """All cost terms times ``k`` (participation cap unchanged), for sensitivity runs."""
        return replace(self, commission_per_share=self.commission_per_share * k,
                       min_commission=self.min_commission * k, half_spread_bps=self.half_spread_bps * k,
                       impact_coef=self.impact_coef * k, borrow_bps_per_year=self.borrow_bps_per_year * k,
                       sec_fee_per_dollar_sold=self.sec_fee_per_dollar_sold * k)

    def slippage_bps(self, notional: float, adv_dollars: float, daily_vol: float) -> float:
        part = abs(notional) / adv_dollars if adv_dollars > 0 else np.inf
        vol = daily_vol if np.isfinite(daily_vol) else 0.02
        return float(self.half_spread_bps + self.impact_coef * vol * np.sqrt(part) * 1e4)

    def commission(self, shares: float) -> float:
        return 0.0 if shares == 0 else max(self.min_commission, abs(shares) * self.commission_per_share)

    def describe(self) -> dict[str, float]:
        return asdict(self)
