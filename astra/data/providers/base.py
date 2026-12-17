"""Provider protocol and the lineage-carrying RawBatch container.

Rules enforced here:
* A provider returns only data it actually retrieved (origin = OBSERVED).
* Data it cannot supply is reported in ``RawBatch.missing``, never synthesised.
* Every batch records provider, dataset, request parameters and retrieval time.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from astra.core.errors import CapabilityNotSupported, DataIntegrityError
from astra.core.hashing import hash_frame
from astra.core.types import Capability, Origin
from astra.data.schemas import SCHEMAS

LINEAGE_COLUMNS = ("provider", "provider_dataset", "retrieved_at", "ingest_batch_id", "origin")


@dataclass
class RawBatch:
    provider: str
    dataset: str
    data: pd.DataFrame
    request: dict[str, Any]
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    point_in_time: bool = False
    source_label: str | None = None
    missing: list[str] = field(default_factory=list)  # requested items the source did not have
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        schema = SCHEMAS.get(self.dataset)
        if schema is None:
            raise DataIntegrityError(f"Unknown dataset '{self.dataset}'")
        if "origin" in self.data.columns and (self.data["origin"] != Origin.OBSERVED.value).any():
            raise DataIntegrityError("Provider batches may only contain observed data (origin='observed')")
        if not self.data.empty:
            self.data = schema.validate(self.data)
        self.data = self._stamp(self.data)

    def _stamp(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["provider"] = self.provider
        out["provider_dataset"] = self.dataset
        out["retrieved_at"] = pd.Timestamp(self.retrieved_at)
        out["ingest_batch_id"] = self.batch_id
        out["origin"] = Origin.OBSERVED.value
        return out

    @property
    def content_hash(self) -> str:
        return hash_frame(self.data.drop(columns=["retrieved_at", "ingest_batch_id"], errors="ignore"))

    def lineage(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "provider": self.provider,
            "dataset": self.dataset,
            "request": self.request,
            "retrieved_at": self.retrieved_at.isoformat(),
            "rows": len(self.data),
            "content_hash": self.content_hash,
            "point_in_time": self.point_in_time,
            "source_label": self.source_label,
            "missing": list(self.missing),
            "notes": list(self.notes),
        }


@runtime_checkable
class MarketDataProvider(Protocol):
    name: str
    capabilities: frozenset[Capability]

    def fetch_daily_bars(self, symbols: Sequence[str], start: date, end: date) -> RawBatch: ...

    def fetch_corporate_actions(self, symbols: Sequence[str], start: date, end: date) -> RawBatch: ...

    def fetch_option_chain(self, underlying: str, as_of: date) -> RawBatch: ...

    def fetch_fundamentals(self, symbols: Sequence[str], start: date, end: date) -> RawBatch: ...


class BaseProvider:
    """Convenience base: unsupported capabilities raise instead of returning anything."""

    name: str = "base"
    capabilities: frozenset[Capability] = frozenset()

    def require(self, cap: Capability) -> None:
        if cap not in self.capabilities:
            raise CapabilityNotSupported(f"Provider '{self.name}' does not supply {cap.value}")

    def fetch_daily_bars(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.DAILY_BARS)
        raise NotImplementedError

    def fetch_corporate_actions(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.CORPORATE_ACTIONS)
        raise NotImplementedError

    def fetch_option_chain(self, underlying: str, as_of: date) -> RawBatch:
        self.require(Capability.OPTION_CHAINS)
        raise NotImplementedError

    def fetch_fundamentals(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.FUNDAMENTALS)
        raise NotImplementedError
