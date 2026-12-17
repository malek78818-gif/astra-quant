"""Paper-trading ledger tests (PostgreSQL). Prices are labelled synthetic fixtures."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from astra.backtest import CostModel
from astra.core.errors import ForbiddenOperation
from astra.db import models as m
from astra.db.models import SCHEMAS
from astra.db.session import create_all, make_engine, session_scope
from astra.paper import FramePriceSource, PaperLedger
from tests.conftest import make_bars

URL = os.environ.get("ASTRA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="ASTRA_TEST_DATABASE_URL not set")
FREE = CostModel(commission_per_share=0, min_commission=0, half_spread_bps=0, impact_coef=0, max_participation=1e9)


@pytest.fixture
def engine():
    eng = make_engine(URL)  # type: ignore[arg-type]
    with eng.begin() as c:
        for s in SCHEMAS:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{s}" CASCADE'))
    create_all(eng)
    yield eng
    eng.dispose()


def prices(actions: pd.DataFrame | None = None) -> tuple[FramePriceSource, pd.DataFrame]:
    b = pd.concat([make_bars("AAA", seed=1), make_bars("SPY", seed=2)])
    return FramePriceSource(b, actions, label="synthetic test fixture"), b


def days(b: pd.DataFrame) -> list:
    return sorted(pd.to_datetime(b["session_date"]).dt.date.unique())


def test_orders_fill_at_next_open_and_equity_matches_hand_accounting(engine):
    src, b = prices()
    d = days(b)
    with session_scope(engine) as s:
        aid = PaperLedger.open_account(s, "t1", 100_000, benchmark="SPY", costs=FREE)
        led = PaperLedger(s, aid, src)
        led.orders_for_targets(pd.Series({"AAA": 0.5}), d[30])
        out = led.process(d[31])
        assert len(out["filled"]) == 1
        bar = src.bar("AAA", d[31])
        close30 = src.bar("AAA", d[30]).close
        shares = np.trunc(0.5 * 100_000 / close30)
        f = led.fills().iloc[0]
        assert f["qty"] == shares and f["price"] == pytest.approx(bar.open) and f["hypothetical"]
        assert out["equity"] == pytest.approx(100_000 - shares * bar.open + shares * bar.close)
        for day in d[32:40]:
            led.process(day)
        curve = led.equity_curve()
        last = src.bar("AAA", d[39]).close
        assert curve["equity"].iloc[-1] == pytest.approx(100_000 - shares * bar.open + shares * last)
        spy0, spy1 = src.bar("SPY", d[31]).close, src.bar("SPY", d[39]).close
        assert curve["benchmark"].iloc[-1] == pytest.approx(100_000 * spy1 / spy0)
        with pytest.raises(ValueError):
            led.process(d[35])  # sessions must move forward


def test_costs_split_dividend_and_expiry(engine):
    b0 = make_bars("AAA", seed=1)
    ex_split, ex_div = b0["session_date"].iloc[40], b0["session_date"].iloc[45]
    acts = pd.DataFrame({"symbol": ["AAA", "AAA"], "action_type": ["split", "dividend"],
                         "ex_date": [ex_split, ex_div], "ratio": [2.0, np.nan], "amount": [np.nan, 0.25]})
    src, b = prices(acts)
    d = days(b)
    with session_scope(engine) as s:
        aid = PaperLedger.open_account(s, "t2", 100_000)
        led = PaperLedger(s, aid, src)
        led.create_order("AAA", 100, d[30])
        led.process(d[31])
        f = led.fills().iloc[0]
        cm = CostModel()
        assert f["commission"] == pytest.approx(max(cm.min_commission, 100 * cm.commission_per_share))
        assert f["price"] > f["reference_price"]  # buys pay slippage
        for day in d[32:46]:
            led.process(day)
        _, pos = led.state()
        assert pos["AAA"] == 200  # split doubled the shares
        fills = led.fills()
        div = fills[fills["kind"] == "dividend"]
        assert div["price"].iloc[0] == pytest.approx(200 * 0.25)
        led.create_order("ZZZ", 10, d[46])  # never priced
        for day in d[47:51]:
            led.process(day)
        status = s.get(m.PaperOrder, s.query(m.PaperOrder.order_id).filter_by(symbol="ZZZ").scalar()).status
        assert status == "expired"


def test_guardrails(engine):
    src, _ = prices()
    with session_scope(engine) as s:
        with pytest.raises(ForbiddenOperation):
            PaperLedger.open_account(s, "real", 1.0, live_money=True)
        aid = PaperLedger.open_account(s, "t3", 1000.0)
        s.add(m.PaperFill(account_id=aid, session_date=pd.Timestamp("2024-01-02").date(), symbol="AAA", qty=1,
                          price=1, reference_price=1, commission=0, slippage_bps=0, kind="fill",
                          price_source="x", hypothetical=False))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()  # the database refused a non-hypothetical fill
