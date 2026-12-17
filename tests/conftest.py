"""Test fixtures.

These frames are SYNTHETIC TEST FIXTURES with known, planted properties. They exist only to verify
code paths (a quality check must catch a defect we put there on purpose) and are never written to
the data store or shown as market data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from astra.core.calendar import sessions


def make_bars(symbol: str = "TEST", start: str = "2024-01-02", end: str = "2024-06-28",
              seed: int = 7, start_px: float = 100.0) -> pd.DataFrame:
    days = sessions(start, end)
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.01, len(days))
    close = start_px * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, 0.003, len(days)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, len(days))) + 1e-4)
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, len(days))) - 1e-4)
    vol = rng.integers(1_000_000, 5_000_000, len(days)).astype(float)
    return pd.DataFrame({"symbol": symbol, "session_date": days, "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol})


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_bars()


def make_option_quotes() -> pd.DataFrame:
    days = sessions("2024-03-01", "2024-03-14")
    rows = []
    for i, d in enumerate(days):
        s = 100.0 + 0.3 * i
        for right, k in (("C", 100.0), ("P", 100.0), ("C", 110.0)):
            intrinsic = max(s - k, 0) if right == "C" else max(k - s, 0)
            mid = intrinsic + 2.0 + 0.05 * i
            rows.append({"contract": f"TEST240419{right}{int(k):05d}", "underlying": "TEST", "quote_time": d,
                         "right": right, "strike": k, "expiry": pd.Timestamp("2024-04-19"),
                         "bid": round(mid - 0.05, 2), "ask": round(mid + 0.05, 2), "bid_size": 10,
                         "ask_size": 12, "volume": 100, "open_interest": 1000, "underlying_price": s})
    return pd.DataFrame(rows)


@pytest.fixture
def option_quotes() -> pd.DataFrame:
    return make_option_quotes()
