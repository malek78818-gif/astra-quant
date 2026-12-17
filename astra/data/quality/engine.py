"""Runs data-quality checks, attaches row flags and gates downstream use.

Contract:
* Rows are never dropped, modified or filled. The engine only adds a ``quality_flags`` column.
* Every issue is kept in the report (and, from M2, persisted to ops.dq_issue).
* Critical issues block use unless an explicit, recorded ``Override`` is supplied.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from astra.config.settings import QualityConfig
from astra.core.errors import DataQualityError
from astra.core.logging import get_logger
from astra.core.types import QualityFlag, Severity
from astra.data.providers.base import RawBatch
from astra.data.quality.checks_bars import BAR_CHECKS
from astra.data.quality.checks_options import OPTION_CHECKS
from astra.data.quality.model import CheckContext, DQIssue, QualityCheck
from astra.data.schemas import SCHEMAS

log = get_logger(__name__)


@dataclass(frozen=True)
class Override:
    """A recorded decision to use data despite critical issues. Reason and author are mandatory."""

    reason: str
    approved_by: str
    rules: tuple[str, ...] = ()  # empty = all critical rules
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not self.reason.strip() or not self.approved_by.strip():
            raise ValueError("An override needs a non-empty reason and approver")


@dataclass
class DQReport:
    dataset: str
    data: pd.DataFrame  # original rows + quality_flags column
    issues: list[DQIssue]
    checks_run: list[str]
    n_rows: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    overrides: list[Override] = field(default_factory=list)

    @property
    def critical(self) -> list[DQIssue]:
        return [i for i in self.issues if i.severity is Severity.CRITICAL]

    @property
    def passed(self) -> bool:
        return not self.critical

    def summary(self) -> dict[str, Any]:
        sev = Counter(i.severity.value for i in self.issues)
        rules = Counter(i.rule for i in self.issues)
        flagged = int((self.data["quality_flags"] != 0).sum()) if "quality_flags" in self.data else 0
        return {
            "dataset": self.dataset,
            "rows": self.n_rows,
            "rows_flagged": flagged,
            "issues_by_severity": dict(sev),
            "issues_by_rule": dict(rules),
            "checks_run": self.checks_run,
            "passed": self.passed,
            "overrides": [o.reason for o in self.overrides],
        }

    def issues_frame(self) -> pd.DataFrame:
        return pd.DataFrame([i.as_dict() for i in self.issues])

    def flag_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for v in self.data.get("quality_flags", pd.Series(dtype=int)):
            for f in QualityFlag:
                if f.value and int(v) & f.value:
                    counts[f.name or str(f.value)] += 1
        return dict(counts)

    def assert_usable(self, override: Override | None = None, block_on_critical: bool = True) -> None:
        """Raise DataQualityError if critical issues are open and not covered by an override."""
        if not block_on_critical:
            return
        open_issues = self.critical
        if override is not None:
            covered = set(override.rules)
            open_issues = [i for i in open_issues if covered and i.rule not in covered]
            self.overrides.append(override)
            log.warning("dq_override_applied", dataset=self.dataset, reason=override.reason,
                        approved_by=override.approved_by, rules=list(override.rules) or "ALL")
        if open_issues:
            rules = sorted({i.rule for i in open_issues})
            raise DataQualityError(
                f"{self.dataset}: {len(open_issues)} unresolved critical data-quality issues ({', '.join(rules)})",
                issues=list(open_issues),
            )


class QualityEngine:
    def __init__(self, config: QualityConfig | None = None, calendar: str = "XNYS",
                 checks: Sequence[QualityCheck] | None = None) -> None:
        self.config = config or QualityConfig()
        self.calendar = calendar
        self._checks: list[QualityCheck] = list(checks) if checks is not None else [*BAR_CHECKS, *OPTION_CHECKS]

    def checks_for(self, dataset: str) -> list[QualityCheck]:
        return [c for c in self._checks if dataset in c.datasets]

    def run(self, dataset: str, df: pd.DataFrame, corporate_actions: pd.DataFrame | None = None,
            extra_issues: Iterable[DQIssue] = ()) -> DQReport:
        schema = SCHEMAS[dataset]
        frame = schema.validate(df) if not df.empty else df.copy()
        frame = frame.reset_index(drop=True)
        flags = pd.Series(0, index=frame.index, dtype="int64")
        if "quality_flags" in frame.columns:
            flags |= frame["quality_flags"].fillna(0).astype("int64")
        ctx = CheckContext(dataset=dataset, config=self.config, calendar=self.calendar,
                           corporate_actions=corporate_actions)
        issues: list[DQIssue] = list(extra_issues)
        ran: list[str] = []
        if not frame.empty:
            for check in self.checks_for(dataset):
                res = check.run(frame, ctx)
                ran.append(check.rule)
                issues.extend(res.issues)
                for idx, bits in res.flags.items():
                    flags.at[idx] = int(flags.at[idx]) | bits
        else:
            issues.append(DQIssue(rule="empty_dataset", severity=Severity.WARNING, dataset=dataset,
                                  message="Dataset is empty; nothing was checked"))
        out = frame.copy()
        out["quality_flags"] = flags
        report = DQReport(dataset=dataset, data=out, issues=issues, checks_run=ran, n_rows=len(out))
        log.info("dq_run", **report.summary())
        return report

    def run_batch(self, batch: RawBatch, corporate_actions: pd.DataFrame | None = None) -> DQReport:
        """Check a provider batch, including lineage-level problems (missing symbols, non-PIT source)."""
        extra: list[DQIssue] = []
        if batch.missing:
            extra.append(DQIssue(
                rule="requested_data_missing", severity=Severity.WARNING, dataset=batch.dataset,
                n_rows=len(batch.missing),
                message=f"Provider '{batch.provider}' had no data for {len(batch.missing)} requested item(s)",
                details={"missing": batch.missing},
            ))
        if not batch.point_in_time:
            extra.append(DQIssue(
                rule="non_pit_source", severity=Severity.INFO, dataset=batch.dataset, n_rows=len(batch.data),
                message=f"Source '{batch.source_label or batch.provider}' does not carry availability "
                        "timestamps; results using it may contain look-ahead or survivorship bias",
            ))
        df = batch.data.copy()
        if not batch.point_in_time and not df.empty:
            df["quality_flags"] = int(QualityFlag.NON_PIT_SOURCE)
        return self.run(batch.dataset, df, corporate_actions=corporate_actions, extra_issues=extra)
