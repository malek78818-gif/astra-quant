"""ThetaData adapter (Theta Terminal v3 REST API, runs locally on the user's machine).

Endpoints used (ThetaData v3 docs):
* ``/v3/option/history/eod``: per-contract end-of-day report with the last NBBO bid/ask at report generation
  (``created``) and the day's trade OHLC/volume. No open interest and no underlying price.
* ``/v3/option/history/open_interest``: open interest as of the END OF THE PREVIOUS trading day
  (OPRA publishes it around 06:30 ET), so ``oi_as_of`` is set to the previous session.
* ``/v3/stock/history/eod``: the underlying's end-of-day report, used for ``underlying_price``.

Quote time is the report's ``created`` timestamp (New York time). The underlying price comes from the stock
EOD report of the same day, so the two can differ by the time between the 16:00 close and option report
generation; the data-quality engine's intrinsic-value check is a warning for that reason.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from astra.core.calendar import offset_sessions
from astra.core.errors import DataIntegrityError
from astra.core.types import Capability
from astra.data.providers.base import BaseProvider, RawBatch
from astra.data.providers.http import HttpClient, RawResponse

NY = "America/New_York"


def occ_symbol(root: str, expiry: pd.Timestamp, right: str, strike: float) -> str:
    """OCC-style contract id: ROOT(6, space padded) + YYMMDD + C/P + strike x 1000 (8 digits)."""
    return f"{root.upper():<6}{expiry:%y%m%d}{right.upper()[0]}{round(strike * 1000):08d}"


def _frame(raw: RawResponse) -> pd.DataFrame:
    """Parse a v3 response in CSV (default) or JSON (array, or {'response': [...]})."""
    text = raw.content.decode("utf-8")
    if not text.strip():
        return pd.DataFrame()
    if text.lstrip().startswith(("[", "{")):
        body = json.loads(text)
        rows = body.get("response", body) if isinstance(body, dict) else body
        if not isinstance(rows, list):
            raise DataIntegrityError("Unexpected ThetaData JSON response shape")
        return pd.DataFrame(rows)
    return pd.read_csv(io.StringIO(text))


class ThetaDataProvider(BaseProvider):
    capabilities = frozenset({Capability.OPTION_CHAINS})

    def __init__(self, base_url: str = "http://127.0.0.1:25503", rate_limit_per_min: int = 600,
                 archive_root: Path | None = None, name: str = "thetadata", client: HttpClient | None = None) -> None:
        self.name = name
        self.http = client or HttpClient(name, base_url, rate_limit_per_min, archive_root=archive_root)

    def _get(self, path: str, **params: Any) -> tuple[pd.DataFrame, str]:
        raw = self.http.get(path, {**params, "format": "csv"})
        return _frame(raw), raw.sha256

    def fetch_option_chain(self, underlying: str, as_of: date, expiration: str = "*",
                           max_dte: int | None = None) -> RawBatch:
        """All contracts' EOD quotes for one underlying on one trading day."""
        self.require(Capability.OPTION_CHAINS)
        sym = underlying.upper()
        day = pd.Timestamp(as_of)
        ds = day.strftime("%Y%m%d")
        extra: dict[str, Any] = {} if max_dte is None else {"max_dte": max_dte}
        req = {"underlying": sym, "as_of": str(day.date()), "expiration": expiration, **extra}
        eod, h1 = self._get("/v3/option/history/eod", symbol=sym, expiration=expiration, start_date=ds,
                            end_date=ds, **extra)
        hashes = [h1]
        if eod.empty:
            return self._batch(pd.DataFrame(), req, [f"{sym}@{day.date()}"], hashes)
        oi, h2 = self._get("/v3/option/history/open_interest", symbol=sym, expiration=expiration, date=ds, **extra)
        stk, h3 = self._get("/v3/stock/history/eod", symbol=sym, start_date=ds, end_date=ds)
        hashes += [h2, h3]
        if stk.empty or "close" not in stk:
            raise DataIntegrityError(f"ThetaData returned no underlying EOD price for {sym} on {day.date()}; "
                                     "option quotes are not stored without an observed underlying price")
        under_px = float(stk["close"].iloc[-1])

        key = ["expiration", "strike", "right"]
        for f in (eod, oi):
            if not f.empty:
                f["expiration"] = pd.to_datetime(f["expiration"])
                f["strike"] = f["strike"].astype(float)
                f["right"] = f["right"].astype(str).str.upper().str[0]
        df = eod.merge(oi[[*key, "open_interest"]], on=key, how="left") if not oi.empty else eod.assign(
            open_interest=float("nan"))
        quote_time = pd.to_datetime(df["created"]).dt.tz_localize(NY)
        prev_session = offset_sessions(day, -1).date()
        out = pd.DataFrame({
            "contract": [occ_symbol(sym, e, r, k) for e, r, k in zip(df["expiration"], df["right"], df["strike"],
                                                                      strict=True)],
            "underlying": sym,
            "quote_time": quote_time,
            "right": df["right"],
            "strike": df["strike"],
            "expiry": df["expiration"],
            "bid": df["bid"].astype(float),
            "ask": df["ask"].astype(float),
            "bid_size": df.get("bid_size"),
            "ask_size": df.get("ask_size"),
            "volume": df.get("volume"),
            "open_interest": df["open_interest"],
            "oi_as_of": prev_session,
            "underlying_price": under_px,
        })
        notes = ["quote = last NBBO at EOD report generation (created); underlying = stock EOD close",
                 "open_interest is as of the previous session's close (OPRA convention)"]
        if df["open_interest"].isna().any():
            notes.append(f"{int(df['open_interest'].isna().sum())} contracts had no open-interest record (left empty)")
        return self._batch(out, req, [], hashes, notes)

    def _batch(self, df: pd.DataFrame, req: dict[str, Any], missing: list[str], hashes: Sequence[str],
               notes: list[str] | None = None) -> RawBatch:
        return RawBatch(provider=self.name, dataset="option_quotes", data=df, request=req, point_in_time=True,
                        source_label="ThetaData (OPRA) via Theta Terminal v3", missing=missing,
                        notes=[f"raw_sha256={h}" for h in hashes] + (notes or []))
