"""Database access for the dashboard. Every function returns real stored rows or an empty frame."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from astra.data.pit_store import PointInTimeStore
from astra.db import models as m
from astra.db.session import make_engine

_ENGINES: dict[str, Engine] = {}


def engine(url: str) -> Engine:
    if url not in _ENGINES:
        _ENGINES[url] = make_engine(url)
    return _ENGINES[url]


@contextmanager
def session(url: str) -> Iterator[Session]:
    with Session(engine(url)) as s:
        yield s


def snapshots(s: Session) -> pd.DataFrame:
    rows = s.execute(select(m.DataSnapshot).order_by(m.DataSnapshot.created_at.desc())).scalars().all()
    return pd.DataFrame([{"snapshot_id": r.snapshot_id, "created_at": r.created_at, "cutoff": r.cutoff_available_at,
                          "batches": len(r.batch_ids), "description": r.description} for r in rows])


def batches(s: Session) -> pd.DataFrame:
    rows = s.execute(select(m.IngestBatch).order_by(m.IngestBatch.ingested_at.desc())).scalars().all()
    return pd.DataFrame([{"batch_id": r.batch_id, "provider": r.provider, "dataset": r.dataset,
                          "source": r.source_label, "rows": r.row_count, "dq_status": r.dq_status,
                          "retrieved_at": r.retrieved_at, "point_in_time": r.point_in_time,
                          "missing": len(r.missing or [])} for r in rows])


def dq_issues(s: Session, batch_ids: list[str] | None = None) -> pd.DataFrame:
    q = select(m.DQIssueRow)
    if batch_ids:
        q = q.where(m.DQIssueRow.batch_id.in_(batch_ids))
    rows = s.execute(q.order_by(m.DQIssueRow.id.desc()).limit(5000)).scalars().all()
    return pd.DataFrame([{"batch_id": r.batch_id, "rule": r.rule, "severity": r.severity, "dataset": r.dataset,
                          "symbol": r.symbol, "start": r.start, "end": r.end, "rows": r.n_rows,
                          "message": r.message, "status": r.status} for r in rows])


def store(s: Session, snapshot_id: str) -> PointInTimeStore:
    return PointInTimeStore(s, snapshot_id)


def option_underlyings(s: Session) -> list[str]:
    q = (select(m.SymbolHistory.symbol).join(m.OptionContract, m.OptionContract.underlying_id ==
                                              m.SymbolHistory.security_id).distinct())
    return sorted(r[0] for r in s.execute(q).all())


def option_dates(s: Session, underlying: str) -> list[pd.Timestamp]:
    q = (select(func.date(func.timezone("America/New_York", m.OptionQuote.quote_time))).distinct()
         .join(m.OptionContract, m.OptionContract.contract_id == m.OptionQuote.contract_id)
         .join(m.SymbolHistory, m.SymbolHistory.security_id == m.OptionContract.underlying_id)
         .where(m.SymbolHistory.symbol == underlying))
    return sorted(pd.Timestamp(r[0]) for r in s.execute(q).all())


def models(s: Session) -> pd.DataFrame:
    from astra.ml.registry import list_models

    return list_models(s)


def paper_accounts(s: Session) -> pd.DataFrame:
    rows = s.execute(select(m.PaperAccount).order_by(m.PaperAccount.created_at)).scalars().all()
    return pd.DataFrame([{"account_id": r.account_id, "name": r.name, "initial_cash": r.initial_cash,
                          "benchmark": r.benchmark, "status": r.status, "created_at": r.created_at} for r in rows])


def adjusted_panel(s: Session, snapshot_id: str, symbols: list[str], days: int = 1500) -> pd.DataFrame:
    """Total-return adjusted closes (sessions x symbols) as known at the snapshot cutoff."""
    st_ = store(s, snapshot_id)
    end = st_.cutoff
    bars = st_.bars(symbols, (end - pd.Timedelta(days=days)).date(), end.date(), as_of=end, adjustment="total")
    if bars.empty:
        return pd.DataFrame()
    return bars.pivot_table(index="session_date", columns="symbol", values="adj_close").sort_index()
