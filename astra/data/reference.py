"""Apply vendor reference data (listing dates, delistings, names, sectors) to ref.* tables.

Sharadar TICKERS describes each company as it is TODAY. Listing/delisting dates are historical facts and are
safe to use point-in-time. Sector and industry are current values: they are stored with
``available_at = retrieval time`` and ``valid_from = retrieval date``, so point-in-time research will not see
them for earlier dates (honest, but it means historical sector exposure needs a point-in-time source).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

import pandas as pd
from sqlalchemy.orm import Session

from astra.core.calendar import offset_sessions
from astra.core.logging import get_logger
from astra.data.ingest import SecurityResolver
from astra.db import models as m

log = get_logger(__name__)


@dataclass
class ReferenceSyncResult:
    securities: int
    delisted: int
    classifications: int


def _d(v: object) -> date | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NaT:
        return None
    return pd.Timestamp(str(v)).date()


def apply_sharadar_tickers(session: Session, tickers: pd.DataFrame, vendor: str = "sharadar",
                           retrieved_at: datetime | None = None) -> ReferenceSyncResult:
    retrieved_at = retrieved_at or datetime.now(UTC)
    resolver = SecurityResolver(session)
    n_sec = n_del = n_cls = 0
    for r in tickers.to_dict("records"):
        first = _d(r.get("firstpricedate")) or retrieved_at.date()
        asset = "etf" if "ETF" in str(r.get("category", "")).upper() else "stock"
        sid = resolver.resolve_vendor(vendor, str(r["permaticker"]), str(r["ticker"]), first, asset)
        sec = session.get(m.Security, sid)
        assert sec is not None
        sec.name = r.get("name") or sec.name
        sec.listed_at = first
        if str(r.get("isdelisted", "N")).upper() == "Y" and _d(r.get("lastpricedate")):
            last = _d(r.get("lastpricedate"))
            assert last is not None
            try:
                sec.delisted_at = offset_sessions(last, 1).date()  # first session without a price
            except ValueError:
                sec.delisted_at = last
            n_del += 1
        n_sec += 1
        if r.get("sector") or r.get("industry"):
            session.add(m.Classification(
                security_id=sid, scheme=f"{vendor}:current", sector=r.get("sector"), industry=r.get("industry"),
                valid_from=retrieved_at.date(), valid_to=None, available_at=retrieved_at,
            ))
            n_cls += 1
    session.flush()
    log.info("reference_sync", vendor=vendor, securities=n_sec, delisted=n_del, classifications=n_cls)
    return ReferenceSyncResult(n_sec, n_del, n_cls)
