"""Column contracts for raw datasets entering the platform."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from astra.core.errors import DataIntegrityError


@dataclass(frozen=True)
class FrameSchema:
    name: str
    required: tuple[str, ...]
    numeric: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()
    key: tuple[str, ...] = ()

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check required columns and coerce types. Unparseable values raise; they are not dropped."""
        missing = [c for c in self.required if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"{self.name}: missing required columns {missing}")
        out = df.copy()
        for c in self.dates:
            try:
                out[c] = pd.to_datetime(out[c], errors="raise")
            except (ValueError, TypeError) as exc:
                raise DataIntegrityError(f"{self.name}: column '{c}' has unparseable dates") from exc
        for c in self.numeric:
            if c in out.columns:
                coerced = pd.to_numeric(out[c], errors="coerce")
                bad = coerced.isna() & out[c].notna() & (out[c].astype(str).str.strip() != "")
                if bad.any():
                    raise DataIntegrityError(
                        f"{self.name}: column '{c}' has {int(bad.sum())} non-numeric values"
                    )
                out[c] = coerced.astype("float64")
        return out


DAILY_BARS = FrameSchema(
    name="daily_bars",
    required=("symbol", "session_date", "open", "high", "low", "close", "volume"),
    numeric=("open", "high", "low", "close", "volume", "adj_close", "vwap"),
    dates=("session_date",),
    key=("symbol", "session_date"),
)

CORPORATE_ACTIONS = FrameSchema(
    name="corporate_actions",
    required=("symbol", "action_type", "ex_date"),
    numeric=("ratio", "amount"),
    dates=("ex_date",),
    key=("symbol", "action_type", "ex_date"),
)

OPTION_QUOTES = FrameSchema(
    name="option_quotes",
    required=(
        "contract", "underlying", "quote_time", "right", "strike", "expiry",
        "bid", "ask", "underlying_price",
    ),
    numeric=("strike", "bid", "ask", "bid_size", "ask_size", "volume", "open_interest", "underlying_price"),
    dates=("quote_time", "expiry"),
    key=("contract", "quote_time"),
)

SCHEMAS = {s.name: s for s in (DAILY_BARS, CORPORATE_ACTIONS, OPTION_QUOTES)}

FUNDAMENTALS = FrameSchema(
    name="fundamentals",
    required=("symbol", "fiscal_period", "period_end", "line_item", "value", "filed_at"),
    numeric=("value",),
    dates=("period_end", "filed_at"),
    key=("symbol", "fiscal_period", "line_item", "filed_at"),
)

SCHEMAS[FUNDAMENTALS.name] = FUNDAMENTALS
