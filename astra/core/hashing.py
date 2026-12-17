"""Deterministic hashing for lineage and reproducibility."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def hash_config(obj: Any) -> str:
    """SHA-256 of a canonical JSON encoding (key order independent)."""
    return hashlib.sha256(stable_json(obj).encode()).hexdigest()


def hash_frame(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame, independent of memory layout but sensitive to order and values."""
    h = hashlib.sha256()
    h.update(stable_json(list(map(str, df.columns))).encode())
    h.update(stable_json([str(t) for t in df.dtypes]).encode())
    h.update(np.asarray(pd.util.hash_pandas_object(df, index=True)).tobytes())
    return h.hexdigest()


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
