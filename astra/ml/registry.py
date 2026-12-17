"""Model registry: artifacts on disk (joblib) with a SHA-256 recorded in ``research.model_version``."""

from __future__ import annotations

import hashlib
import subprocess
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from astra.core.errors import DataIntegrityError
from astra.db import models as m


def code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip()[:40]
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register_model(session: Session, model: Any, *, artifact_dir: str | Path, name: str, model_kind: str,
                   task: str, target: str, horizon: int, params: dict[str, Any], features: list[str],
                   train_start: date, train_end: date, data_source: str, oos_metrics: dict[str, Any],
                   snapshot_id: str | None = None, notes: str | None = None) -> str:
    model_id = uuid.uuid4().hex
    d = Path(artifact_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{model_id}.joblib"
    joblib.dump({"model": model, "features": features}, path)
    row = m.ModelVersion(
        model_id=model_id, name=name, model_kind=model_kind, task=task, target=target, horizon=horizon,
        params=params, features=features,
        feature_hash=hashlib.sha256("\n".join(features).encode()).hexdigest(),
        train_start=train_start, train_end=train_end, data_source=data_source, snapshot_id=snapshot_id,
        oos_metrics=oos_metrics, artifact_path=str(path), artifact_sha256=_sha256(path),
        code_version=code_version(), status="candidate", notes=notes,
    )
    session.add(row)
    session.flush()
    return model_id


def load_model(session: Session, model_id: str) -> tuple[Any, m.ModelVersion]:
    row = session.get(m.ModelVersion, model_id)
    if row is None:
        raise KeyError(model_id)
    path = Path(row.artifact_path)
    if _sha256(path) != row.artifact_sha256:
        raise DataIntegrityError(f"artifact for model {model_id} does not match its recorded hash")
    blob = joblib.load(path)
    if list(blob["features"]) != list(row.features):
        raise DataIntegrityError("artifact feature list differs from the registry entry")
    return blob["model"], row


def set_status(session: Session, model_id: str, status: str) -> None:
    if status not in {"candidate", "approved", "retired"}:
        raise ValueError("status must be candidate, approved or retired")
    row = session.get(m.ModelVersion, model_id)
    if row is None:
        raise KeyError(model_id)
    row.status = status


def list_models(session: Session) -> pd.DataFrame:
    rows = session.execute(select(m.ModelVersion).order_by(m.ModelVersion.created_at.desc())).scalars().all()
    return pd.DataFrame([{c: getattr(r, c) for c in ("model_id", "name", "model_kind", "target", "horizon",
                                                     "train_start", "train_end", "status", "created_at",
                                                     "data_source")} for r in rows])
