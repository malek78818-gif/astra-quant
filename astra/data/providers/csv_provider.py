"""File-based provider for data the user exported from a real vendor.

Layout under ``root``::

    daily_bars/<SYMBOL>.csv          symbol,session_date,open,high,low,close,volume[,adj_close]
    corporate_actions/<SYMBOL>.csv   symbol,action_type,ex_date[,ratio,amount]
    option_quotes/<UNDERLYING>/<YYYY-MM-DD>.csv

The provider requires a ``source_label`` naming who produced the files, so lineage is never anonymous.
Files that do not exist are reported as missing; nothing is generated in their place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from astra.core.errors import ConfigError
from astra.core.types import Capability
from astra.data.providers.base import BaseProvider, RawBatch


class CsvFileProvider(BaseProvider):
    capabilities = frozenset({Capability.DAILY_BARS, Capability.CORPORATE_ACTIONS, Capability.OPTION_CHAINS})

    def __init__(self, name: str, root: str | Path, source_label: str, point_in_time: bool = False) -> None:
        if not source_label or not source_label.strip():
            raise ConfigError(f"Provider '{name}': source_label is required for file-based data")
        self.name = name
        self.root = Path(root)
        self.source_label = source_label
        self.point_in_time = point_in_time

    def _read_many(self, folder: str, symbols: Sequence[str]) -> tuple[pd.DataFrame, list[str]]:
        frames: list[pd.DataFrame] = []
        missing: list[str] = []
        for sym in symbols:
            p = self.root / folder / f"{sym.upper()}.csv"
            if not p.exists():
                missing.append(sym.upper())
                continue
            frames.append(pd.read_csv(p))
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return df, missing

    def _batch(self, dataset: str, df: pd.DataFrame, request: Mapping[str, object], missing: list[str]) -> RawBatch:
        return RawBatch(
            provider=self.name,
            dataset=dataset,
            data=df,
            request=dict(request),
            point_in_time=self.point_in_time,
            source_label=self.source_label,
            missing=missing,
        )

    def fetch_daily_bars(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.DAILY_BARS)
        df, missing = self._read_many("daily_bars", symbols)
        if not df.empty:
            d = pd.to_datetime(df["session_date"])
            df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
        req = {"symbols": list(symbols), "start": str(start), "end": str(end)}
        return self._batch("daily_bars", df, req, missing)

    def fetch_corporate_actions(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.CORPORATE_ACTIONS)
        df, missing = self._read_many("corporate_actions", symbols)
        if not df.empty:
            d = pd.to_datetime(df["ex_date"])
            df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
        req = {"symbols": list(symbols), "start": str(start), "end": str(end)}
        return self._batch("corporate_actions", df, req, missing)

    def fetch_option_chain(self, underlying: str, as_of: date) -> RawBatch:
        self.require(Capability.OPTION_CHAINS)
        p = self.root / "option_quotes" / underlying.upper() / f"{pd.Timestamp(as_of).date()}.csv"
        req = {"underlying": underlying.upper(), "as_of": str(as_of)}
        if not p.exists():
            return self._batch("option_quotes", pd.DataFrame(), req, [f"{underlying.upper()}@{as_of}"])
        return self._batch("option_quotes", pd.read_csv(p), req, [])
