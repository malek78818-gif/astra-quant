"""Offline tests for the ThetaData v3 adapter.

CSV bodies below are HAND-WRITTEN TEST FIXTURES shaped like the documented Theta Terminal v3 responses.
They are not market data.
"""

from datetime import date

import httpx
import pandas as pd
import pytest

from astra.core.errors import DataIntegrityError
from astra.data.providers.http import HttpClient
from astra.data.providers.thetadata import ThetaDataProvider, occ_symbol
from astra.data.quality import QualityEngine

EOD = """symbol,expiration,strike,right,created,last_trade,open,high,low,close,volume,count,bid_size,bid_exchange,bid,bid_condition,ask_size,ask_exchange,ask,ask_condition
TST,2024-04-19,100.000,CALL,2024-03-05T17:15:00.000,2024-03-05T15:59:01.000,3.1,3.6,3.0,3.4,120,30,10,1,3.30,0,12,1,3.45,0
TST,2024-04-19,100.000,PUT,2024-03-05T17:15:00.000,2024-03-05T15:58:00.000,2.5,2.9,2.4,2.6,90,20,8,1,2.55,0,9,1,2.70,0
TST,2024-04-19,110.000,CALL,2024-03-05T17:15:00.000,2024-03-05T15:30:00.000,0.6,0.7,0.5,0.6,40,8,20,1,0.55,0,25,1,0.65,0
"""
OI = """symbol,expiration,strike,right,timestamp,open_interest
TST,2024-04-19,100.000,CALL,2024-03-05T06:30:00.000,1500
TST,2024-04-19,100.000,PUT,2024-03-05T06:30:00.000,1200
"""
STK = """symbol,created,open,high,low,close,volume
TST,2024-03-05T17:15:00.000,100.0,101.5,99.5,101.0,1000000
"""


def provider(bodies):
    reqs = []

    def handler(req):
        reqs.append(req)
        return httpx.Response(200, text=bodies[req.url.path], headers={"content-type": "text/csv"})

    http = HttpClient("thetadata", "http://127.0.0.1:25503", 1000, transport=httpx.MockTransport(handler),
                      sleep=lambda s: None)
    return ThetaDataProvider(client=http), reqs


PATHS = {"/v3/option/history/eod": EOD, "/v3/option/history/open_interest": OI, "/v3/stock/history/eod": STK}


def test_occ_symbol():
    assert occ_symbol("AAPL", pd.Timestamp("2024-04-19"), "C", 170.0) == "AAPL  240419C00170000"
    assert occ_symbol("SPY", pd.Timestamp("2025-01-17"), "put", 452.5) == "SPY   250117P00452500"


def test_chain_parsing_and_conventions():
    p, reqs = provider(PATHS)
    b = p.fetch_option_chain("tst", date(2024, 3, 5))
    df = b.data.sort_values("contract").reset_index(drop=True)
    assert len(df) == 3 and set(df["right"]) == {"C", "P"}
    assert all(r.url.params["format"] == "csv" for r in reqs)
    assert reqs[0].url.params["start_date"] == "20240305"
    assert (df["quote_time"] == pd.Timestamp("2024-03-05 17:15", tz="America/New_York")).all()
    assert (df["underlying_price"] == 101.0).all()
    assert str(df["oi_as_of"].iloc[0]) == "2024-03-04"  # OI is as of the previous session
    c100 = df[df["contract"] == "TST   240419C00100000"].iloc[0]
    assert c100["bid"] == 3.30 and c100["ask"] == 3.45 and c100["open_interest"] == 1500
    assert pd.isna(df[df["strike"] == 110.0]["open_interest"].iloc[0])  # absent OI left empty
    assert any("no open-interest record" in n for n in b.notes)
    rep = QualityEngine().run_batch(b)
    assert rep.passed


def test_no_quotes_reported_missing():
    p, _ = provider({**PATHS, "/v3/option/history/eod": ""})
    b = p.fetch_option_chain("TST", date(2024, 3, 5))
    assert b.data.empty and b.missing == ["TST@2024-03-05"]


def test_missing_underlying_price_raises():
    p, _ = provider({**PATHS, "/v3/stock/history/eod": "symbol,created,open,high,low,close,volume\n"})
    with pytest.raises(DataIntegrityError, match="underlying"):
        p.fetch_option_chain("TST", date(2024, 3, 5))
