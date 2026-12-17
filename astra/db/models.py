"""SQLAlchemy ORM models.

Schemas:
  ref       identities, symbols, classifications, contracts (slowly changing, with validity ranges)
  market    observed market data with full lineage; rows are append-only
  ops       ingest batches, data-quality issues and overrides, data snapshots
  research  experiments (later milestones add models, predictions, signals)

Every market row has ``available_at``: the first moment the value could have been known. Point-in-time reads
filter on it. Rows are never updated in place: a correction is a new row with a later ``available_at``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}
SCHEMAS = ("ref", "market", "ops", "research", "sim")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)
    type_annotation_map = {dict[str, Any]: JSONB, list[Any]: JSONB}


TS = DateTime(timezone=True)


class LineageMixin:
    """Columns every observed market row carries."""

    provider: Mapped[str] = mapped_column(String(64))
    provider_dataset: Mapped[str] = mapped_column(String(64))
    retrieved_at: Mapped[datetime] = mapped_column(TS)
    ingest_batch_id: Mapped[str] = mapped_column(String(32), ForeignKey("ops.ingest_batch.batch_id"), index=True)
    origin: Mapped[str] = mapped_column(String(16), default="observed")
    quality_flags: Mapped[int] = mapped_column(BigInteger, default=0)
    available_at: Mapped[datetime] = mapped_column(TS)
    available_at_inferred: Mapped[bool] = mapped_column(Boolean, default=False)


# ----------------------------------------------------------------------------------------------- ref
class Security(Base):
    __tablename__ = "security"
    __table_args__ = {"schema": "ref"}

    security_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_type: Mapped[str] = mapped_column(String(16))
    name: Mapped[str | None] = mapped_column(String(256))
    figi: Mapped[str | None] = mapped_column(String(16), unique=True)
    cik: Mapped[str | None] = mapped_column(String(16))
    vendor_ids: Mapped[dict[str, Any]] = mapped_column(default=dict)  # {"sharadar": "...", ...}
    listed_at: Mapped[date | None] = mapped_column(Date)
    delisted_at: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())


class SymbolHistory(Base):
    __tablename__ = "symbol_history"
    __table_args__ = (
        UniqueConstraint("symbol", "valid_from", name="symbol_from"),
        Index("ix_symbol_history_symbol", "symbol"),
        {"schema": "ref"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"))
    symbol: Mapped[str] = mapped_column(String(32))
    exchange: Mapped[str | None] = mapped_column(String(16))
    valid_from: Mapped[date] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)  # exclusive; NULL = still valid


class Classification(Base):
    __tablename__ = "classification"
    __table_args__ = {"schema": "ref"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"), index=True)
    scheme: Mapped[str] = mapped_column(String(32))
    sector: Mapped[str | None] = mapped_column(String(128))
    industry: Mapped[str | None] = mapped_column(String(128))
    valid_from: Mapped[date] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    available_at: Mapped[datetime] = mapped_column(TS)


class OptionContract(Base):
    __tablename__ = "option_contract"
    __table_args__ = (CheckConstraint("option_right in ('C','P')", name="right"), {"schema": "ref"})

    contract_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    occ_symbol: Mapped[str] = mapped_column(String(32), unique=True)
    underlying_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"), index=True)
    option_right: Mapped[str] = mapped_column(String(1))
    strike: Mapped[float] = mapped_column(Float)
    expiry: Mapped[date] = mapped_column(Date)
    style: Mapped[str] = mapped_column(String(16), default="american")
    multiplier: Mapped[float] = mapped_column(Float, default=100.0)
    deliverable: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    adjusted: Mapped[bool] = mapped_column(Boolean, default=False)


# -------------------------------------------------------------------------------------------- market
class BarDaily(LineageMixin, Base):
    __tablename__ = "bar_daily"
    __table_args__ = (
        UniqueConstraint("security_id", "session_date", "provider", "available_at", name="bar_version"),
        Index("ix_bar_daily_lookup", "security_id", "session_date", "available_at"),
        {"schema": "market"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"))
    session_date: Mapped[date] = mapped_column(Date)
    open: Mapped[float | None] = mapped_column(Float)
    high: Mapped[float | None] = mapped_column(Float)
    low: Mapped[float | None] = mapped_column(Float)
    close: Mapped[float | None] = mapped_column(Float)
    volume: Mapped[float | None] = mapped_column(Float)
    vwap: Mapped[float | None] = mapped_column(Float)
    vendor_adj_close: Mapped[float | None] = mapped_column(Float)  # stored for DQ reconciliation only


class CorporateAction(LineageMixin, Base):
    __tablename__ = "corporate_action"
    __table_args__ = (
        UniqueConstraint("security_id", "action_type", "ex_date", "provider", "available_at", name="ca_version"),
        {"schema": "market"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"), index=True)
    action_type: Mapped[str] = mapped_column(String(32))
    ex_date: Mapped[date] = mapped_column(Date)
    ratio: Mapped[float | None] = mapped_column(Float)
    amount: Mapped[float | None] = mapped_column(Float)
    record_date: Mapped[date | None] = mapped_column(Date)
    pay_date: Mapped[date | None] = mapped_column(Date)


class Fundamental(LineageMixin, Base):
    __tablename__ = "fundamental"
    __table_args__ = (
        Index("ix_fundamental_lookup", "security_id", "line_item", "available_at"),
        {"schema": "market"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("ref.security.security_id"))
    fiscal_period: Mapped[str] = mapped_column(String(16))  # e.g. 2024Q3, 2024FY
    dimension: Mapped[str] = mapped_column(String(16), default="ARQ")  # as-reported quarterly etc.
    period_end: Mapped[date] = mapped_column(Date)
    line_item: Mapped[str] = mapped_column(String(64))
    value: Mapped[float | None] = mapped_column(Float)
    filed_at: Mapped[datetime] = mapped_column(TS)
    restated: Mapped[bool] = mapped_column(Boolean, default=False)


class OptionQuote(LineageMixin, Base):
    __tablename__ = "option_quote"
    __table_args__ = (
        UniqueConstraint("contract_id", "quote_time", "provider", "available_at", name="oq_version"),
        {"schema": "market"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    contract_id: Mapped[int] = mapped_column(ForeignKey("ref.option_contract.contract_id"), index=True)
    quote_time: Mapped[datetime] = mapped_column(TS)
    bid: Mapped[float | None] = mapped_column(Float)
    ask: Mapped[float | None] = mapped_column(Float)
    bid_size: Mapped[float | None] = mapped_column(Float)
    ask_size: Mapped[float | None] = mapped_column(Float)
    volume: Mapped[float | None] = mapped_column(Float)
    open_interest: Mapped[float | None] = mapped_column(Float)
    oi_as_of: Mapped[date | None] = mapped_column(Date)
    underlying_price: Mapped[float | None] = mapped_column(Float)


class DatasetRef(Base):
    """Pointer to bulk Parquet partitions (full option chains, intraday bars)."""

    __tablename__ = "dataset_ref"
    __table_args__ = {"schema": "market"}

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    uri: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    row_count: Mapped[int] = mapped_column(BigInteger)
    time_start: Mapped[datetime | None] = mapped_column(TS)
    time_end: Mapped[datetime | None] = mapped_column(TS)
    schema_version: Mapped[int] = mapped_column(Integer, default=1)
    ingest_batch_id: Mapped[str | None] = mapped_column(ForeignKey("ops.ingest_batch.batch_id"))


# ----------------------------------------------------------------------------------------------- ops
class IngestBatch(Base):
    __tablename__ = "ingest_batch"
    __table_args__ = {"schema": "ops"}

    batch_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    provider: Mapped[str] = mapped_column(String(64))
    dataset: Mapped[str] = mapped_column(String(64))
    source_label: Mapped[str | None] = mapped_column(String(256))
    point_in_time: Mapped[bool] = mapped_column(Boolean)
    request: Mapped[dict[str, Any]] = mapped_column(default=dict)
    retrieved_at: Mapped[datetime] = mapped_column(TS)
    ingested_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())
    row_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    missing: Mapped[list[Any]] = mapped_column(default=list)
    dq_status: Mapped[str] = mapped_column(String(16))  # passed | warnings | blocked
    dq_summary: Mapped[dict[str, Any]] = mapped_column(default=dict)


class DQIssueRow(Base):
    __tablename__ = "dq_issue"
    __table_args__ = {"schema": "ops"}

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    batch_id: Mapped[str] = mapped_column(ForeignKey("ops.ingest_batch.batch_id"), index=True)
    rule: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(16))
    dataset: Mapped[str] = mapped_column(String(64))
    symbol: Mapped[str | None] = mapped_column(String(32))
    start: Mapped[datetime | None] = mapped_column(TS)
    end: Mapped[datetime | None] = mapped_column(TS)
    n_rows: Mapped[int] = mapped_column(Integer)
    message: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(16), default="open")  # open | overridden | resolved
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())


class DQOverride(Base):
    __tablename__ = "dq_override"
    __table_args__ = {"schema": "ops"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[str] = mapped_column(ForeignKey("ops.ingest_batch.batch_id"), index=True)
    rules: Mapped[list[Any]] = mapped_column(default=list)  # empty = all critical rules
    reason: Mapped[str] = mapped_column(Text)
    approved_by: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())


class DataSnapshot(Base):
    __tablename__ = "data_snapshot"
    __table_args__ = {"schema": "ops"}

    snapshot_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())
    cutoff_available_at: Mapped[datetime] = mapped_column(TS)
    batch_ids: Mapped[list[Any]] = mapped_column()
    content_hash: Mapped[str] = mapped_column(String(64))
    description: Mapped[str | None] = mapped_column(Text)


# ------------------------------------------------------------------------------------------ research
class Experiment(Base):
    __tablename__ = "experiment"
    __table_args__ = {"schema": "research"}

    experiment_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    hypothesis: Mapped[str | None] = mapped_column(Text)  # pre-registered before results are seen
    config: Mapped[dict[str, Any]] = mapped_column()
    config_hash: Mapped[str] = mapped_column(String(64))
    snapshot_id: Mapped[str] = mapped_column(ForeignKey("ops.data_snapshot.snapshot_id"))
    code_version: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="created")
    started_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(TS)


class ModelVersion(Base):
    """A trained model: what it predicts, the data and window it saw, its out-of-sample record, and where the
    serialised artifact lives (with a hash so a tampered or swapped file is refused on load)."""

    __tablename__ = "model_version"
    __table_args__ = {"schema": "research"}

    model_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    model_kind: Mapped[str] = mapped_column(String(32))
    task: Mapped[str] = mapped_column(String(16))
    target: Mapped[str] = mapped_column(String(64))
    horizon: Mapped[int] = mapped_column(Integer)
    params: Mapped[dict[str, Any]] = mapped_column()
    features: Mapped[list[Any]] = mapped_column()
    feature_hash: Mapped[str] = mapped_column(String(64))
    train_start: Mapped[date] = mapped_column(Date)
    train_end: Mapped[date] = mapped_column(Date)
    data_source: Mapped[str] = mapped_column(Text)
    snapshot_id: Mapped[str | None] = mapped_column(ForeignKey("ops.data_snapshot.snapshot_id"))
    oos_metrics: Mapped[dict[str, Any]] = mapped_column()
    artifact_path: Mapped[str] = mapped_column(Text)
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    code_version: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="candidate")
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())
    notes: Mapped[str | None] = mapped_column(Text)


# ------------------------------------------------------------------------------------------ sim (paper trading)
class PaperAccount(Base):
    """A hypothetical account. Nothing in the ``sim`` schema is connected to a broker or to real money."""

    __tablename__ = "paper_account"
    __table_args__ = {"schema": "sim"}

    account_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    initial_cash: Mapped[float] = mapped_column(Float)
    benchmark: Mapped[str | None] = mapped_column(String(16))
    config: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())
    status: Mapped[str] = mapped_column(String(16), default="active")


class PaperOrder(Base):
    __tablename__ = "paper_order"
    __table_args__ = (
        CheckConstraint("qty <> 0", name="nonzero_qty"),
        Index("ix_paper_order_account_status", "account_id", "status"),
        {"schema": "sim"},
    )

    order_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("sim.paper_account.account_id"))
    created_at: Mapped[datetime] = mapped_column(TS)
    decision_date: Mapped[date] = mapped_column(Date)
    symbol: Mapped[str] = mapped_column(String(16))
    qty: Mapped[float] = mapped_column(Float)  # signed shares
    order_type: Mapped[str] = mapped_column(String(16), default="market_on_open")
    status: Mapped[str] = mapped_column(String(16), default="pending")
    reason: Mapped[str | None] = mapped_column(Text)
    signal: Mapped[dict[str, Any] | None] = mapped_column()
    expires_after_sessions: Mapped[int] = mapped_column(Integer, default=3)


class PaperFill(Base):
    __tablename__ = "paper_fill"
    __table_args__ = (CheckConstraint("hypothetical", name="always_hypothetical"), {"schema": "sim"})

    fill_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    order_id: Mapped[str | None] = mapped_column(ForeignKey("sim.paper_order.order_id"))
    account_id: Mapped[str] = mapped_column(ForeignKey("sim.paper_account.account_id"))
    session_date: Mapped[date] = mapped_column(Date)
    symbol: Mapped[str] = mapped_column(String(16))
    qty: Mapped[float] = mapped_column(Float)
    price: Mapped[float] = mapped_column(Float)
    reference_price: Mapped[float] = mapped_column(Float)
    commission: Mapped[float] = mapped_column(Float)
    slippage_bps: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(24))  # fill | split | dividend | delisting
    price_source: Mapped[str] = mapped_column(Text)
    hypothetical: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    recorded_at: Mapped[datetime] = mapped_column(TS, server_default=func.now())


class PaperMark(Base):
    __tablename__ = "paper_mark"
    __table_args__ = (UniqueConstraint("account_id", "session_date"), {"schema": "sim"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("sim.paper_account.account_id"))
    session_date: Mapped[date] = mapped_column(Date)
    cash: Mapped[float] = mapped_column(Float)
    positions: Mapped[dict[str, Any]] = mapped_column()
    equity: Mapped[float] = mapped_column(Float)
    benchmark_value: Mapped[float | None] = mapped_column(Float)
    stale_symbols: Mapped[list[Any]] = mapped_column()
    price_source: Mapped[str] = mapped_column(Text)
