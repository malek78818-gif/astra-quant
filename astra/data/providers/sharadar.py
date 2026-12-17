"""Sharadar (Nasdaq Data Link) adapter: SEP prices, ACTIONS, SF1 fundamentals, TICKERS reference data.

Vendor conventions this adapter handles (Sharadar SEP documentation):
* SEP ``open/high/low/close/volume`` are adjusted for splits and stock dividends as of retrieval;
  ``closeunadj`` is unadjusted; ``closeadj`` is adjusted for splits, dividends and spin-offs.
  Astra stores UNADJUSTED bars, so open/high/low/volume are un-split using the cumulative split factor implied
  by ``closeunadj / close``, snapped to the product of recorded splits when they agree (see ``_unsplit``).
* ACTIONS ``value``: splits give new shares per old share; dividends are split-adjusted cash amounts, which are
  converted back to the amount actually paid per share on the ex-date.
* SF1 is wide; only as-reported dimensions (ARQ, ARY, ART) are fetched because they are not restated, and
  ``datekey`` (the SEC filing date) becomes ``filed_at`` at 23:59 New York (filing time of day is unknown).
* Tickers reused by another company are uniquified by Sharadar; ``permaticker`` is the permanent id.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from astra.core.errors import ConfigError, DataIntegrityError
from astra.core.types import Capability
from astra.data.providers.base import BaseProvider, RawBatch
from astra.data.providers.http import HttpClient

DEFAULT_SF1_ITEMS = (
    "revenue", "cor", "gp", "opinc", "netinc", "eps", "epsdil", "ncfo", "capex", "fcf", "assets", "liabilities",
    "equity", "debt", "cashneq", "sharesbas", "shareswadil", "dps",
)
AS_REPORTED_DIMENSIONS = ("ARQ", "ARY", "ART")
DELISTING_ACTIONS = {"delisted", "bankruptcyliquidation", "voluntarydelisting", "regulatorydelisting",
                     "acquisitionby", "mergerfrom"}
PRICE_ACTIONS = {"split": "split", "dividend": "dividend", "spinoffdividend": "spinoff_dividend"}
SPLIT_SNAP_TOL = 2e-3  # closeunadj/close is computed from rounded prices; snap within 0.2%


def _chunks(items: Sequence[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(items), n):
        yield list(items[i:i + n])


class SharadarProvider(BaseProvider):
    capabilities = frozenset({Capability.DAILY_BARS, Capability.CORPORATE_ACTIONS, Capability.FUNDAMENTALS,
                              Capability.CLASSIFICATIONS})
    path = "/datatables/SHARADAR/{table}.json"

    def __init__(self, api_key: str | None, base_url: str = "https://data.nasdaq.com/api/v3",
                 rate_limit_per_min: int = 300, archive_root: Path | None = None, name: str = "sharadar",
                 client: HttpClient | None = None, ticker_chunk: int = 50) -> None:
        if not api_key:
            raise ConfigError("Sharadar needs an API key: set ASTRA_SHARADAR_API_KEY")
        self.name = name
        self._key = api_key
        self.http = client or HttpClient(name, base_url, rate_limit_per_min, archive_root=archive_root)
        self.ticker_chunk = ticker_chunk

    # ------------------------------------------------------------------ raw table access
    def table(self, datatable: str, /, **filters: Any) -> tuple[pd.DataFrame, list[str]]:
        """Fetch every page of a datatable. Returns (frame, raw response hashes)."""
        params = {k.replace("__", "."): v for k, v in filters.items()}
        params.update({"api_key": self._key, "qopts.per_page": 10000})
        frames, hashes, cursor = [], [], None
        while True:
            p = dict(params)
            if cursor:
                p["qopts.cursor_id"] = cursor
            raw = self.http.get(self.path.format(table=datatable), p)
            hashes.append(raw.sha256)
            body = json.loads(raw.content)
            try:
                cols = [c["name"] for c in body["datatable"]["columns"]]
                rows = body["datatable"]["data"]
            except (KeyError, TypeError) as exc:
                raise DataIntegrityError(f"Unexpected Sharadar response shape for {datatable}") from exc
            frames.append(pd.DataFrame(rows, columns=cols))
            cursor = (body.get("meta") or {}).get("next_cursor_id")
            if not cursor:
                break
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return df, hashes

    def _batch(self, dataset: str, df: pd.DataFrame, request: dict[str, Any], missing: list[str],
               hashes: list[str], notes: list[str] | None = None) -> RawBatch:
        return RawBatch(provider=self.name, dataset=dataset, data=df, request=request, point_in_time=True,
                        source_label="Sharadar via Nasdaq Data Link", missing=missing,
                        notes=[f"raw_sha256={h}" for h in hashes] + (notes or []))

    # ------------------------------------------------------------------ reference
    def fetch_tickers(self, symbols: Sequence[str] | None = None, table: str = "SEP") -> pd.DataFrame:
        frames = []
        if symbols:
            for chunk in _chunks([s.upper() for s in symbols], self.ticker_chunk):
                frames.append(self.table("TICKERS", table=table, ticker=",".join(chunk))[0])
        else:
            frames.append(self.table("TICKERS", table=table)[0])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _actions_raw(self, symbols: Sequence[str], start: date | None = None,
                     end: date | None = None) -> tuple[pd.DataFrame, list[str]]:
        frames, hashes = [], []
        for chunk in _chunks([s.upper() for s in symbols], self.ticker_chunk):
            f: dict[str, Any] = {"ticker": ",".join(chunk)}
            if start:
                f["date__gte"] = str(start)
            if end:
                f["date__lte"] = str(end)
            df, h = self.table("ACTIONS", **f)
            frames.append(df)
            hashes += h
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not out.empty:
            out["date"] = pd.to_datetime(out["date"])
            out["action"] = out["action"].str.lower()
        return out, hashes

    def fetch_reference_events(self, symbols: Sequence[str]) -> pd.DataFrame:
        """Delistings and ticker changes (used to maintain ref.security / ref.symbol_history)."""
        acts, _ = self._actions_raw(symbols)
        if acts.empty:
            return acts
        keep = DELISTING_ACTIONS | {"tickerchangefrom", "tickerchangeto", "listed"}
        return acts[acts["action"].isin(keep)].reset_index(drop=True)

    # ------------------------------------------------------------------ prices
    def fetch_daily_bars(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.DAILY_BARS)
        syms = [s.upper() for s in symbols]
        frames, hashes = [], []
        for chunk in _chunks(syms, self.ticker_chunk):
            df, h = self.table("SEP", ticker=",".join(chunk), date__gte=str(start), date__lte=str(end))
            frames.append(df)
            hashes += h
        sep = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        tickers = self.fetch_tickers(syms)
        splits_all, h2 = self._actions_raw(syms, start=None, end=None)
        hashes += h2
        missing = sorted(set(syms) - set(sep["ticker"])) if not sep.empty else syms
        if sep.empty:
            return self._batch("daily_bars", pd.DataFrame(), {"symbols": syms, "start": str(start),
                                                               "end": str(end)}, missing, hashes)
        out, notes = self._unsplit(sep, splits_all)
        perma = dict(zip(tickers["ticker"], tickers["permaticker"], strict=False)) if not tickers.empty else {}
        out["vendor_id"] = out["symbol"].map(perma).astype("object")
        return self._batch("daily_bars", out, {"symbols": syms, "start": str(start), "end": str(end)},
                           missing, hashes, notes)

    @staticmethod
    def _unsplit(sep: pd.DataFrame, actions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Rebuild unadjusted OHLCV from split-adjusted SEP rows (see module docstring)."""
        notes: list[str] = []
        sep = sep.copy()
        sep["date"] = pd.to_datetime(sep["date"])
        parts = []
        for tkr, g in sep.groupby("ticker", sort=True):
            g = g.sort_values("date")
            raw = (g["closeunadj"] / g["close"]).to_numpy(dtype=float)
            sp = actions[(actions.get("ticker") == tkr) & (actions.get("action") == "split")] \
                if not actions.empty else pd.DataFrame(columns=["date", "value"])
            cum = np.ones(len(g))
            for d, v in zip(sp["date"], sp["value"].astype(float), strict=False):
                cum[g["date"].to_numpy() < np.datetime64(d)] *= v
            agree = np.abs(raw / cum - 1.0) <= SPLIT_SNAP_TOL
            factor = np.where(agree, cum, raw)
            if (~agree).any():
                notes.append(f"{tkr}: {int((~agree).sum())} rows where closeunadj/close disagrees with recorded "
                             "splits; vendor ratio used and data-quality checks will report the move")
            parts.append(pd.DataFrame({
                "symbol": tkr,
                "session_date": g["date"].to_numpy(),
                "open": g["open"].to_numpy(dtype=float) * factor,
                "high": g["high"].to_numpy(dtype=float) * factor,
                "low": g["low"].to_numpy(dtype=float) * factor,
                "close": g["closeunadj"].to_numpy(dtype=float),
                "volume": g["volume"].to_numpy(dtype=float) / factor,
                "adj_close": g["closeadj"].to_numpy(dtype=float),
                "vendor_lastupdated": g["lastupdated"].to_numpy() if "lastupdated" in g else None,
            }))
        return pd.concat(parts, ignore_index=True), notes

    # ------------------------------------------------------------------ corporate actions
    def fetch_corporate_actions(self, symbols: Sequence[str], start: date, end: date) -> RawBatch:
        self.require(Capability.CORPORATE_ACTIONS)
        syms = [s.upper() for s in symbols]
        acts, hashes = self._actions_raw(syms)  # full history: needed to un-adjust dividends for later splits
        req = {"symbols": syms, "start": str(start), "end": str(end)}
        if acts.empty:
            return self._batch("corporate_actions", pd.DataFrame(), req, syms, hashes)
        rows = []
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        for tkr, g in acts.groupby("ticker"):
            split_rows = g[g["action"] == "split"]
            split_dates = list(pd.to_datetime(split_rows["date"]))
            split_vals = [float(v) for v in split_rows["value"].tolist()]
            for rec in g[g["action"].isin(PRICE_ACTIONS)].to_dict("records"):
                ex = pd.Timestamp(rec["date"])
                if not (lo <= ex <= hi):
                    continue
                kind = PRICE_ACTIONS[str(rec["action"])]
                value = float(rec["value"])
                if kind == "split":
                    rows.append({"symbol": tkr, "action_type": "split", "ex_date": ex, "ratio": value,
                                 "amount": np.nan})
                else:
                    later = float(np.prod([v for d, v in zip(split_dates, split_vals, strict=True) if d > ex]))
                    rows.append({"symbol": tkr, "action_type": kind, "ex_date": ex, "ratio": np.nan,
                                 "amount": value * later})
        df = pd.DataFrame(rows, columns=["symbol", "action_type", "ex_date", "ratio", "amount"])
        missing = sorted(set(syms) - set(acts["ticker"]))
        return self._batch("corporate_actions", df, req, missing, hashes,
                           ["dividend amounts converted from split-adjusted to as-paid per share"])

    # ------------------------------------------------------------------ fundamentals
    def fetch_fundamentals(self, symbols: Sequence[str], start: date, end: date,
                           items: Sequence[str] = DEFAULT_SF1_ITEMS) -> RawBatch:
        self.require(Capability.FUNDAMENTALS)
        syms = [s.upper() for s in symbols]
        frames, hashes = [], []
        cols = ["ticker", "dimension", "datekey", "reportperiod", *items]
        for chunk in _chunks(syms, self.ticker_chunk):
            df, h = self.table("SF1", ticker=",".join(chunk), dimension=",".join(AS_REPORTED_DIMENSIONS),
                               datekey__gte=str(start), datekey__lte=str(end), qopts__columns=",".join(cols))
            frames.append(df)
            hashes += h
        sf1 = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        req = {"symbols": syms, "start": str(start), "end": str(end), "items": list(items)}
        if sf1.empty:
            return self._batch("fundamentals", pd.DataFrame(), req, syms, hashes)
        present = [c for c in items if c in sf1.columns]
        long = sf1.melt(id_vars=["ticker", "dimension", "datekey", "reportperiod"], value_vars=present,
                        var_name="line_item", value_name="value")
        filed = pd.to_datetime(long["datekey"]) + pd.Timedelta(hours=23, minutes=59)
        out = pd.DataFrame({
            "symbol": long["ticker"],
            "fiscal_period": long["dimension"] + ":" + pd.to_datetime(long["reportperiod"]).dt.strftime("%Y-%m-%d"),
            "dimension": long["dimension"],
            "period_end": pd.to_datetime(long["reportperiod"]),
            "line_item": long["line_item"],
            "value": pd.to_numeric(long["value"], errors="coerce"),
            "filed_at": filed.dt.tz_localize("America/New_York"),
            "restated": False,
        })
        missing = sorted(set(syms) - set(sf1["ticker"]))
        return self._batch("fundamentals", out, req, missing, hashes,
                           ["filed_at = SEC filing date (datekey) at 23:59 New York; time of day unknown"])

    @staticmethod
    def parse_csv(text: str) -> pd.DataFrame:  # bulk-export helper (qopts.export zip contents)
        return pd.read_csv(io.StringIO(text))
