"""Offline tests for the Sharadar adapter.

Responses below are HAND-WRITTEN TEST FIXTURES shaped like the documented Nasdaq Data Link datatables API.
They are not market data and are used only to exercise parsing and conversion logic.
"""

import json
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest

from astra.core.errors import ConfigError
from astra.data.providers.http import HttpClient
from astra.data.providers.sharadar import SharadarProvider
from astra.data.quality import QualityEngine


def dt(cols, rows, cursor=None):
    return {"datatable": {"data": rows, "columns": [{"name": c, "type": "String"} for c in cols]},
            "meta": {"next_cursor_id": cursor}}


SEP_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj", "lastupdated"]
# Fixture: 2:1 split effective 2024-03-04. Split-adjusted OHLC (as Sharadar publishes), unadjusted close.
SEP_ROWS = [
    ["TST", "2024-02-28", 50.0, 51.0, 49.5, 50.5, 2000.0, 50.5, 101.0, "2024-12-01"],
    ["TST", "2024-02-29", 50.5, 52.0, 50.0, 51.0, 2200.0, 51.0, 102.0, "2024-12-01"],
    ["TST", "2024-03-01", 51.0, 51.5, 50.5, 51.2, 2100.0, 51.2, 102.4, "2024-12-01"],
    ["TST", "2024-03-04", 51.2, 52.5, 51.0, 52.0, 4000.0, 52.0, 52.0, "2024-12-01"],
    ["TST", "2024-03-05", 52.0, 53.0, 51.8, 52.6, 3900.0, 52.6, 52.6, "2024-12-01"],
]
ACT_COLS = ["date", "action", "ticker", "name", "value", "contraticker", "contraname"]
ACT_ROWS = [
    ["2024-02-15", "dividend", "TST", "Test Co", 0.25, None, None],  # split-adjusted amount
    ["2024-03-04", "split", "TST", "Test Co", 2.0, None, None],
]
TICKER_COLS = ["table", "permaticker", "ticker", "name", "exchange", "isdelisted", "category", "sector",
               "industry", "firstpricedate", "lastpricedate"]
TICKER_ROWS = [["SEP", 123456, "TST", "Test Co", "NYSE", "N", "Domestic Common Stock", "Technology",
                "Software", "2010-01-04", "2024-12-01"]]


class Router:
    def __init__(self, pages):
        self.pages = pages  # table -> list of bodies (consumed in order) or single body
        self.requests: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        table = req.url.path.rsplit("/", 1)[-1].removesuffix(".json")
        body = self.pages[table]
        if isinstance(body, list):
            body = body.pop(0)
        return httpx.Response(200, json=body)


def provider(pages):
    r = Router(pages)
    http = HttpClient("sharadar", "https://data.nasdaq.com/api/v3", 1000, transport=httpx.MockTransport(r),
                      sleep=lambda s: None)
    return SharadarProvider("KEY", client=http), r


def test_requires_api_key():
    with pytest.raises(ConfigError, match="ASTRA_SHARADAR_API_KEY"):
        SharadarProvider(None)


def test_pagination_and_key_redaction():
    p, r = provider({"SEP": [dt(SEP_COLS, SEP_ROWS[:2], cursor="abc"), dt(SEP_COLS, SEP_ROWS[2:])]})
    df, hashes = p.table("SEP", ticker="TST")
    assert len(df) == 5 and len(hashes) == 2
    assert r.requests[1].url.params["qopts.cursor_id"] == "abc"
    assert all("KEY" not in raw.url for raw in p.http.responses)


def test_daily_bars_are_unsplit_and_lineage_tagged():
    p, _ = provider({"SEP": dt(SEP_COLS, SEP_ROWS), "TICKERS": dt(TICKER_COLS, TICKER_ROWS),
                     "ACTIONS": dt(ACT_COLS, ACT_ROWS)})
    b = p.fetch_daily_bars(["tst"], date(2024, 2, 1), date(2024, 3, 31))
    d = b.data.set_index("session_date")
    pre, post = d.loc["2024-02-29"], d.loc["2024-03-04"]
    assert pre["close"] == 102.0 and pre["open"] == pytest.approx(101.0) and pre["high"] == pytest.approx(104.0)
    assert pre["volume"] == pytest.approx(1100.0)
    assert post["open"] == pytest.approx(51.2) and post["volume"] == pytest.approx(4000.0)
    assert (b.data["vendor_id"] == 123456).all()
    assert b.point_in_time and any(n.startswith("raw_sha256=") for n in b.notes)


def test_unsplit_bars_pass_adjustment_reconciliation_with_converted_actions():
    pages = {"SEP": dt(SEP_COLS, SEP_ROWS), "TICKERS": dt(TICKER_COLS, TICKER_ROWS),
             "ACTIONS": [dt(ACT_COLS, ACT_ROWS), dt(ACT_COLS, ACT_ROWS)]}
    p, _ = provider(pages)
    bars = p.fetch_daily_bars(["TST"], date(2024, 2, 1), date(2024, 3, 31))
    acts = p.fetch_corporate_actions(["TST"], date(2024, 1, 1), date(2024, 12, 31))
    rep = QualityEngine().run("daily_bars", bars.data, corporate_actions=acts.data)
    assert not [i for i in rep.issues if i.rule in {"adjustment_inconsistent", "unexplained_split_like_move"}]


def test_dividends_converted_to_as_paid_amounts():
    p, _ = provider({"ACTIONS": dt(ACT_COLS, ACT_ROWS)})
    acts = p.fetch_corporate_actions(["TST"], date(2024, 1, 1), date(2024, 12, 31)).data.set_index("action_type")
    assert acts.loc["dividend", "amount"] == pytest.approx(0.50)  # 0.25 split-adjusted x 2 later split
    assert acts.loc["split", "ratio"] == 2.0


def test_split_mismatch_is_noted_not_hidden():
    rows = [r.copy() for r in SEP_ROWS]
    rows[0][8] = 120.0  # closeunadj inconsistent with the recorded split
    p, _ = provider({"SEP": dt(SEP_COLS, rows), "TICKERS": dt(TICKER_COLS, TICKER_ROWS),
                     "ACTIONS": dt(ACT_COLS, ACT_ROWS)})
    b = p.fetch_daily_bars(["TST"], date(2024, 2, 1), date(2024, 3, 31))
    assert any("disagrees with recorded splits" in n for n in b.notes)


def test_missing_ticker_is_reported():
    p, _ = provider({"SEP": dt(SEP_COLS, SEP_ROWS), "TICKERS": dt(TICKER_COLS, TICKER_ROWS),
                     "ACTIONS": dt(ACT_COLS, ACT_ROWS)})
    b = p.fetch_daily_bars(["TST", "NOPE"], date(2024, 2, 1), date(2024, 3, 31))
    assert b.missing == ["NOPE"]


def test_fundamentals_long_format_with_filing_times():
    cols = ["ticker", "dimension", "datekey", "reportperiod", "revenue", "netinc"]
    rows = [["TST", "ARQ", "2024-05-02", "2024-03-31", 1000.0, 100.0],
            ["TST", "ARY", "2024-02-20", "2023-12-31", 3900.0, None]]
    p, r = provider({"SF1": dt(cols, rows)})
    b = p.fetch_fundamentals(["TST"], date(2024, 1, 1), date(2024, 12, 31), items=("revenue", "netinc"))
    q = r.requests[0].url.params
    assert q["dimension"] == "ARQ,ARY,ART" and q["datekey.gte"] == "2024-01-01"
    df = b.data
    assert len(df) == 4 and set(df["fiscal_period"]) == {"ARQ:2024-03-31", "ARY:2023-12-31"}
    row = df[(df["line_item"] == "revenue") & (df["dimension"] == "ARQ")].iloc[0]
    assert row["filed_at"] == pd.Timestamp("2024-05-02 23:59", tz="America/New_York")
    assert np.isnan(df[(df["line_item"] == "netinc") & (df["dimension"] == "ARY")]["value"].iloc[0])


def test_unexpected_shape_raises():
    p, _ = provider({"SEP": {"error": "nope"}})
    with pytest.raises(Exception, match="Unexpected Sharadar response"):
        p.table("SEP")


def test_fixture_is_json_serialisable():  # guards against accidental non-JSON fixtures
    json.dumps(dt(SEP_COLS, SEP_ROWS))
