"""Shared enumerations and small value types."""

from __future__ import annotations

from enum import IntFlag, StrEnum


class AssetType(StrEnum):
    STOCK = "stock"
    ETF = "etf"
    OPTION = "option"
    INDEX = "index"


class Capability(StrEnum):
    DAILY_BARS = "daily_bars"
    CORPORATE_ACTIONS = "corporate_actions"
    FUNDAMENTALS = "fundamentals"
    CLASSIFICATIONS = "classifications"
    ETF_HOLDINGS = "etf_holdings"
    OPTION_CHAINS = "option_chains"


class Origin(StrEnum):
    """Where a value came from. Model output is never presented as observed data."""

    OBSERVED = "observed"  # retrieved from a market-data provider
    MODEL = "model"  # computed by a model (theoretical price, fitted IV surface, ...)


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "critical": 2}[self.value]


class QualityFlag(IntFlag):
    """Bit flags attached to individual rows. Rows are flagged, never dropped."""

    NONE = 0
    DUPLICATE_TIMESTAMP = 1 << 0
    MISSING_SESSION_AFTER = 1 << 1
    OHLC_INCONSISTENT = 1 << 2
    NON_POSITIVE_PRICE = 1 << 3
    NEGATIVE_VOLUME = 1 << 4
    STALE_PRICE = 1 << 5
    ABNORMAL_RETURN = 1 << 6
    UNEXPLAINED_SPLIT_LIKE_MOVE = 1 << 7
    ADJUSTMENT_INCONSISTENT = 1 << 8
    CROSSED_QUOTE = 1 << 9
    STALE_QUOTE = 1 << 10
    ZERO_BID = 1 << 11
    WIDE_SPREAD = 1 << 12
    NON_SESSION_DATE = 1 << 13
    MISSING_VALUE = 1 << 14
    NON_PIT_SOURCE = 1 << 15
    INTRINSIC_VIOLATION = 1 << 16
