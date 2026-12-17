"""Compute registered features on a bar panel, per security, with declared lags and a disk cache."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from astra.core.hashing import hash_config, hash_frame
from astra.core.logging import get_logger
from astra.features.registry import REGISTRY, FeatureSpec

log = get_logger(__name__)


def panel_from_store_bars(bars: pd.DataFrame, use_adjusted: bool = True) -> pd.DataFrame:
    """Convert ``PointInTimeStore.bars(..., adjustment='total')`` output to the feature-engine panel."""
    b = bars.copy()
    if use_adjusted and "adj_close" in b:
        for c in ("open", "high", "low", "close", "volume"):
            b[c] = b[f"adj_{c}"]
    return b[["symbol", "session_date", "open", "high", "low", "close", "volume"]]


class FeatureEngine:
    def __init__(self, specs: Sequence[FeatureSpec] | None = None, cache_dir: Path | None = None) -> None:
        self.specs = list(specs) if specs is not None else list(REGISTRY.values())
        self.cache_dir = cache_dir

    def compute(self, panel: pd.DataFrame, benchmark: pd.Series | None = None) -> pd.DataFrame:
        """Return a frame indexed by (symbol, session_date) with one column per feature.

        ``panel``: symbol, session_date, open, high, low, close, volume. ``benchmark``: close series indexed by
        session_date (needed only by features with ``needs_benchmark``; those are NaN without it).
        """
        cache_path = None
        if self.cache_dir is not None:
            key = hash_config({"panel": hash_frame(panel.reset_index(drop=True)),
                               "bench": None if benchmark is None else hash_frame(benchmark.to_frame()),
                               "specs": sorted(s.key for s in self.specs)})
            cache_path = self.cache_dir / f"features_{key}.parquet"
            if cache_path.exists():
                return pd.read_parquet(cache_path)
        parts = []
        for sym, g in panel.sort_values(["symbol", "session_date"]).groupby("symbol", sort=True):
            g = g.reset_index(drop=True)
            if benchmark is not None:
                g["bench_close"] = pd.to_datetime(g["session_date"]).map(benchmark).to_numpy()
            cols: dict[str, pd.Series] = {}
            for s in self.specs:
                if s.needs_benchmark and "bench_close" not in g:
                    cols[s.name] = pd.Series(float("nan"), index=g.index)
                    continue
                missing = [c for c in s.inputs if c not in g]
                if missing:
                    raise KeyError(f"Feature {s.name} needs columns {missing}")
                v = s.fn(g, **s.params).astype(float)
                cols[s.name] = v.shift(s.lag) if s.lag else v
            f = pd.DataFrame(cols)
            f.insert(0, "session_date", pd.to_datetime(g["session_date"]))
            f.insert(0, "symbol", sym)
            parts.append(f)
        out = pd.concat(parts, ignore_index=True).set_index(["symbol", "session_date"]) if parts else pd.DataFrame()
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(cache_path)
        log.info("features_computed", features=len(self.specs), rows=len(out))
        return out

    def catalog(self) -> pd.DataFrame:
        return pd.DataFrame([{"name": s.name, "kind": s.kind, "lookback": s.lookback, "lag": s.lag,
                              "version": s.version, "inputs": ",".join(s.inputs), "description": s.description}
                             for s in self.specs])
