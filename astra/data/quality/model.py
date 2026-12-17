"""Data-quality value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from astra.config.settings import QualityConfig
from astra.core.types import QualityFlag, Severity


@dataclass(frozen=True)
class DQIssue:
    rule: str
    severity: Severity
    dataset: str
    message: str
    symbol: str | None = None
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    n_rows: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity.value,
            "dataset": self.dataset,
            "symbol": self.symbol,
            "start": None if self.start is None else str(self.start),
            "end": None if self.end is None else str(self.end),
            "n_rows": self.n_rows,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class CheckContext:
    dataset: str
    config: QualityConfig = field(default_factory=QualityConfig)
    calendar: str = "XNYS"
    corporate_actions: pd.DataFrame | None = None  # columns: symbol, action_type, ex_date, ratio, amount


@dataclass
class CheckOutput:
    issues: list[DQIssue] = field(default_factory=list)
    flags: dict[int, int] = field(default_factory=dict)  # row index -> QualityFlag bits

    def flag(self, idx: Any, bit: QualityFlag) -> None:
        self.flags[idx] = self.flags.get(idx, 0) | int(bit)


class QualityCheck(Protocol):
    @property
    def rule(self) -> str: ...

    @property
    def datasets(self) -> tuple[str, ...]: ...

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput: ...
