"""Persist provider batches with lineage, availability times and data-quality results.

Every row of a batch is stored, including rows with quality flags: failed checks are recorded, not discarded.
A batch with open critical issues is marked ``blocked`` and cannot enter a data snapshot until an explicit
override is recorded (see ``astra.data.snapshot``).

Availability (``available_at``):
* taken from the batch when the source supplies it (``available_at`` column, ``filed_at`` for fundamentals,
  ``announced_at`` for corporate actions);
* otherwise inferred conservatively and marked ``available_at_inferred = true``:
  daily bars -> session close (16:00 New York) + ``bar_publication_lag``;
  corporate actions -> 00:00 New York on the ex-date;
  option quotes -> the quote timestamp.
Fundamentals without a filing timestamp are rejected: they cannot be used point-in-time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from astra.core.errors import DataIntegrityError
from astra.core.logging import get_logger
from astra.data.providers.base import RawBatch
from astra.data.quality import DQReport, QualityEngine
from astra.db import models as m

log = get_logger(__name__)
NY = "America/New_York"


@dataclass
class IngestResult:
    batch_id: str
    rows: int
    dq_status: str
    report: DQReport


def _session_close_utc(d: pd.Series, lag: timedelta) -> pd.Series:
    local = pd.to_datetime(d).dt.normalize() + pd.Timedelta(hours=16)
    return local.dt.tz_localize(NY).dt.tz_convert("UTC") + lag


def _midnight_ny_utc(d: pd.Series) -> pd.Series:
    return pd.to_datetime(d).dt.normalize().dt.tz_localize(NY).dt.tz_convert("UTC")


def _utc(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s)
    return t.dt.tz_localize(NY).dt.tz_convert("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")


def _none(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if v is pd.NaT:
        return None
    return v


class SecurityResolver:
    """Map (symbol, date) to a permanent security_id via ref.symbol_history, creating new identities."""

    def __init__(self, session: Session) -> None:
        self.s = session
        self._cache: dict[tuple[str, date], int] = {}

    def resolve(self, symbol: str, on: date, asset_type: str = "stock", create: bool = True) -> int | None:
        key = (symbol.upper(), on)
        if key in self._cache:
            return self._cache[key]
        q = (
            select(m.SymbolHistory.security_id)
            .where(m.SymbolHistory.symbol == symbol.upper())
            .where(m.SymbolHistory.valid_from <= on)
            .where((m.SymbolHistory.valid_to.is_(None)) | (m.SymbolHistory.valid_to > on))
        )
        sid = self.s.execute(q).scalar_one_or_none()
        if sid is None:
            # A symbol whose recorded history starts later than `on`: extend it back rather than fork identity.
            later = self.s.execute(
                select(m.SymbolHistory).where(m.SymbolHistory.symbol == symbol.upper())
                .order_by(m.SymbolHistory.valid_from)
            ).scalars().first()
            if later is not None and later.valid_from > on:
                later.valid_from = on
                sid = later.security_id
            elif create:
                sec = m.Security(asset_type=asset_type, vendor_ids={})
                self.s.add(sec)
                self.s.flush()
                self.s.add(m.SymbolHistory(security_id=sec.security_id, symbol=symbol.upper(), valid_from=on))
                self.s.flush()
                sid = sec.security_id
        if sid is not None:
            self._cache[key] = sid
        return sid

    def resolve_vendor(self, vendor: str, vendor_id: str, symbol: str, on: date, asset_type: str = "stock") -> int:
        """Resolve by a vendor's permanent id (e.g. Sharadar permaticker); record the symbol if new."""
        sec = self.s.execute(
            select(m.Security).where(m.Security.vendor_ids[vendor].astext == str(vendor_id))
        ).scalar_one_or_none()
        if sec is None:
            sid = self.resolve(symbol, on, asset_type, create=False)
            if sid is not None:
                sec = self.s.get(m.Security, sid)
                taken = sec is not None and sec.vendor_ids.get(vendor) not in (None, str(vendor_id))
                if taken:
                    sec = None  # ticker reused by a different company: new identity
            if sec is None:
                sec = m.Security(asset_type=asset_type, vendor_ids={})
                self.s.add(sec)
                self.s.flush()
            sec.vendor_ids = {**sec.vendor_ids, vendor: str(vendor_id)}
        self.s.flush()
        sym = symbol.upper()
        hist = self.s.execute(
            select(m.SymbolHistory).where(m.SymbolHistory.security_id == sec.security_id,
                                          m.SymbolHistory.symbol == sym)
        ).scalars().first()
        if hist is None:
            # close any open interval of this symbol held by another security (ticker reuse)
            for other in self.s.execute(
                select(m.SymbolHistory).where(m.SymbolHistory.symbol == sym, m.SymbolHistory.valid_to.is_(None),
                                              m.SymbolHistory.security_id != sec.security_id)
            ).scalars():
                other.valid_to = on
            self.s.add(m.SymbolHistory(security_id=sec.security_id, symbol=sym, valid_from=on))
        elif hist.valid_from > on:
            hist.valid_from = on
        self.s.flush()
        self._cache.clear()
        return sec.security_id

    def resolve_frame(self, df: pd.DataFrame, date_col: str, asset_type: str = "stock",
                      vendor: str | None = None) -> pd.Series:
        first = df.groupby("symbol")[date_col].min()
        ids: dict[Any, int | None]
        if vendor and "vendor_id" in df.columns and df["vendor_id"].notna().all():
            vid = df.groupby("symbol")["vendor_id"].first().to_dict()
            ids = {sym: self.resolve_vendor(vendor, str(vid[sym]), str(sym), pd.Timestamp(d).date(), asset_type)
                   for sym, d in first.items()}
        else:
            ids = {sym: self.resolve(str(sym), pd.Timestamp(d).date(), asset_type) for sym, d in first.items()}
        return df["symbol"].map(ids)


class IngestService:
    def __init__(self, session: Session, engine: QualityEngine | None = None,
                 bar_publication_lag: timedelta = timedelta(hours=2)) -> None:
        self.s = session
        self.dq = engine or QualityEngine()
        self.lag = bar_publication_lag
        self.resolver = SecurityResolver(session)

    # ------------------------------------------------------------------ public
    def ingest(self, batch: RawBatch, asset_type: str = "stock",
               corporate_actions: pd.DataFrame | None = None) -> IngestResult:
        report = self.dq.run_batch(batch, corporate_actions=corporate_actions)
        status = "blocked" if report.critical else ("warnings" if report.issues else "passed")
        self._write_batch_row(batch, report, status)
        data = report.data
        if not data.empty:
            writer = {
                "daily_bars": self._write_bars,
                "corporate_actions": self._write_actions,
                "fundamentals": self._write_fundamentals,
                "option_quotes": self._write_option_quotes,
            }[batch.dataset]
            writer(batch, data, asset_type)
        self._write_issues(batch, report)
        self.s.flush()
        log.info("ingested", batch_id=batch.batch_id, dataset=batch.dataset, rows=len(data), dq_status=status)
        return IngestResult(batch.batch_id, len(data), status, report)

    # ------------------------------------------------------------------ helpers
    def _write_batch_row(self, batch: RawBatch, report: DQReport, status: str) -> None:
        self.s.add(m.IngestBatch(
            batch_id=batch.batch_id, provider=batch.provider, dataset=batch.dataset,
            source_label=batch.source_label, point_in_time=batch.point_in_time, request=batch.request,
            retrieved_at=batch.retrieved_at, row_count=len(batch.data), content_hash=batch.content_hash,
            missing=batch.missing, dq_status=status, dq_summary=report.summary(),
        ))
        self.s.flush()

    def _write_issues(self, batch: RawBatch, report: DQReport) -> None:
        rows = []
        for i in report.issues:
            d = i.as_dict()
            rows.append({
                "batch_id": batch.batch_id, "rule": i.rule, "severity": i.severity.value, "dataset": i.dataset,
                "symbol": i.symbol, "start": _none(i.start), "end": _none(i.end), "n_rows": i.n_rows,
                "message": i.message, "details": d["details"], "status": "open",
            })
        if rows:
            self.s.execute(insert(m.DQIssueRow), rows)

    @staticmethod
    def _lineage(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "provider": df["provider"], "provider_dataset": df["provider_dataset"],
            "retrieved_at": df["retrieved_at"], "ingest_batch_id": df["ingest_batch_id"],
            "origin": df["origin"], "quality_flags": df["quality_flags"].astype("int64"),
        })

    @staticmethod
    def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = [
            {str(k): v for k, v in r.items()} for r in df.astype(object).where(df.notna(), None).to_dict("records")
        ]
        for r in recs:
            for k, v in r.items():
                if isinstance(v, pd.Timestamp):
                    r[k] = v.to_pydatetime()
        return recs

    def _availability(self, df: pd.DataFrame, given: str | None, inferred: pd.Series) -> tuple[pd.Series, pd.Series]:
        if given and given in df.columns and df[given].notna().all():
            return _utc(df[given]), pd.Series(False, index=df.index)
        return inferred, pd.Series(True, index=df.index)

    def _write_bars(self, batch: RawBatch, df: pd.DataFrame, asset_type: str) -> None:
        sid = self.resolver.resolve_frame(df, "session_date", asset_type, vendor=batch.provider)
        avail, inferred = self._availability(df, "available_at", _session_close_utc(df["session_date"], self.lag))
        out = self._lineage(df).assign(
            security_id=sid.astype("int64"), session_date=pd.to_datetime(df["session_date"]).dt.date,
            open=df["open"], high=df["high"], low=df["low"], close=df["close"], volume=df["volume"],
            vwap=df.get("vwap"), vendor_adj_close=df.get("adj_close"),
            available_at=avail, available_at_inferred=inferred,
        )
        self.s.execute(insert(m.BarDaily), self._records(out))

    def _write_actions(self, batch: RawBatch, df: pd.DataFrame, asset_type: str) -> None:
        sid = self.resolver.resolve_frame(df, "ex_date", asset_type)
        avail, inferred = self._availability(df, "announced_at", _midnight_ny_utc(df["ex_date"]))
        out = self._lineage(df).assign(
            security_id=sid.astype("int64"), action_type=df["action_type"].str.lower(),
            ex_date=pd.to_datetime(df["ex_date"]).dt.date, ratio=df.get("ratio"), amount=df.get("amount"),
            available_at=avail, available_at_inferred=inferred,
        )
        self.s.execute(insert(m.CorporateAction), self._records(out))

    def _write_fundamentals(self, batch: RawBatch, df: pd.DataFrame, asset_type: str) -> None:
        if df["filed_at"].isna().any():
            raise DataIntegrityError("Fundamentals without a filing timestamp cannot be stored point-in-time")
        sid = self.resolver.resolve_frame(df, "period_end", asset_type)
        out = self._lineage(df).assign(
            security_id=sid.astype("int64"), fiscal_period=df["fiscal_period"].astype(str),
            dimension=df.get("dimension", pd.Series("ARQ", index=df.index)),
            period_end=pd.to_datetime(df["period_end"]).dt.date, line_item=df["line_item"], value=df["value"],
            filed_at=_utc(df["filed_at"]), restated=df.get("restated", pd.Series(False, index=df.index)),
            available_at=_utc(df["filed_at"]), available_at_inferred=False,
        )
        self.s.execute(insert(m.Fundamental), self._records(out))

    def _write_option_quotes(self, batch: RawBatch, df: pd.DataFrame, asset_type: str) -> None:
        under = df.rename(columns={"underlying": "symbol"})
        und_ids = self.resolver.resolve_frame(under, "quote_time", asset_type)
        contract_ids: dict[str, int] = {}
        for occ, g in df.assign(_uid=und_ids.values).groupby("contract"):
            row = g.iloc[0]
            existing = self.s.execute(
                select(m.OptionContract.contract_id).where(m.OptionContract.occ_symbol == str(occ))
            ).scalar_one_or_none()
            if existing is None:
                c = m.OptionContract(
                    occ_symbol=str(occ), underlying_id=int(row["_uid"]),
                    option_right=str(row["right"]).upper()[0], strike=float(row["strike"]),
                    expiry=pd.Timestamp(row["expiry"]).date(),
                    multiplier=float(row["multiplier"]) if "multiplier" in g and pd.notna(row["multiplier"]) else 100.0,
                )
                self.s.add(c)
                self.s.flush()
                existing = c.contract_id
            contract_ids[str(occ)] = existing
        qt = _utc(df["quote_time"])
        avail, inferred = self._availability(df, "available_at", qt)
        oi_as_of = (pd.to_datetime(df["oi_as_of"]).dt.date if "oi_as_of" in df.columns else
                    pd.Series([None] * len(df), index=df.index))
        out = self._lineage(df).assign(
            contract_id=df["contract"].astype(str).map(contract_ids), quote_time=qt, bid=df["bid"], ask=df["ask"],
            bid_size=df.get("bid_size"), ask_size=df.get("ask_size"), volume=df.get("volume"),
            open_interest=df.get("open_interest"), oi_as_of=oi_as_of, underlying_price=df["underlying_price"],
            available_at=avail, available_at_inferred=inferred,
        )
        self.s.execute(insert(m.OptionQuote), self._records(out))
