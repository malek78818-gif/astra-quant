"""Immutable data snapshots: the frozen set of ingest batches an experiment reads from."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from astra.core.errors import DataQualityError
from astra.core.hashing import hash_config
from astra.core.logging import get_logger
from astra.db import models as m

log = get_logger(__name__)


def record_override(session: Session, batch_id: str, reason: str, approved_by: str,
                    rules: Sequence[str] = ()) -> m.DQOverride:
    """Record an explicit decision to use a blocked batch. Covered issues move to status 'overridden'."""
    if not reason.strip() or not approved_by.strip():
        raise ValueError("An override needs a non-empty reason and approver")
    ov = m.DQOverride(batch_id=batch_id, rules=list(rules), reason=reason, approved_by=approved_by)
    session.add(ov)
    q = update(m.DQIssueRow).where(m.DQIssueRow.batch_id == batch_id, m.DQIssueRow.severity == "critical")
    if rules:
        q = q.where(m.DQIssueRow.rule.in_(list(rules)))
    session.execute(q.values(status="overridden"))
    session.flush()
    log.warning("dq_override_recorded", batch_id=batch_id, rules=list(rules) or "ALL", approved_by=approved_by)
    return ov


def _open_critical(session: Session, batch_ids: Sequence[str]) -> list[m.DQIssueRow]:
    return list(session.execute(
        select(m.DQIssueRow).where(m.DQIssueRow.batch_id.in_(list(batch_ids)),
                                   m.DQIssueRow.severity == "critical", m.DQIssueRow.status == "open")
    ).scalars())


def create_snapshot(session: Session, cutoff: datetime, batch_ids: Sequence[str] | None = None,
                    description: str | None = None) -> m.DataSnapshot:
    """Freeze the batches retrieved up to ``cutoff``. Refuses batches with open critical DQ issues."""
    if cutoff.tzinfo is None:
        raise ValueError("cutoff must be timezone-aware")
    q = select(m.IngestBatch).where(m.IngestBatch.retrieved_at <= cutoff)
    if batch_ids is not None:
        q = q.where(m.IngestBatch.batch_id.in_(list(batch_ids)))
    batches = list(session.execute(q.order_by(m.IngestBatch.batch_id)).scalars())
    if batch_ids is not None and len(batches) != len(set(batch_ids)):
        found = {b.batch_id for b in batches}
        raise ValueError(f"Batches not found or retrieved after cutoff: {sorted(set(batch_ids) - found)}")
    ids = [b.batch_id for b in batches]
    blocking = _open_critical(session, ids)
    if blocking:
        rules = sorted({f"{i.batch_id[:8]}:{i.rule}" for i in blocking})
        raise DataQualityError(
            f"{len(blocking)} open critical data-quality issues block this snapshot: {', '.join(rules)}. "
            "Fix the data or record an override.", issues=list(blocking))
    content_hash = hash_config(
        {"cutoff": cutoff.isoformat(), "batches": [[b.batch_id, b.content_hash] for b in batches]}
    )
    snap = m.DataSnapshot(snapshot_id=uuid.uuid4().hex, cutoff_available_at=cutoff, batch_ids=ids,
                          content_hash=content_hash, description=description)
    session.add(snap)
    session.flush()
    log.info("snapshot_created", snapshot_id=snap.snapshot_id, batches=len(ids), cutoff=cutoff.isoformat())
    return snap
