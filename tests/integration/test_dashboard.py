"""Smoke test: every dashboard page renders from a fixture database without errors.

The fixture database holds synthetic, labelled data only ("synthetic test fixture")."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from astra.data.ingest import IngestService
from astra.data.providers.base import RawBatch
from astra.data.snapshot import create_snapshot
from astra.db.models import SCHEMAS
from astra.db.session import create_all, make_engine, session_scope
from astra.paper import FramePriceSource, PaperLedger
from tests.conftest import make_bars, make_option_quotes

URL = os.environ.get("ASTRA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="ASTRA_TEST_DATABASE_URL not set")
PAGES = ["overview", "data_quality", "market_data", "features", "research", "options", "backtest",
         "options_backtest", "ml", "signals_risk", "paper"]


@pytest.fixture(scope="module")
def fixture_db():
    eng = make_engine(URL)  # type: ignore[arg-type]
    with eng.begin() as c:
        for s in SCHEMAS:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{s}" CASCADE'))
    create_all(eng)
    when = datetime(2026, 12, 1, tzinfo=UTC)
    bars = pd.concat([make_bars(s, start="2021-01-04", end="2024-06-28", seed=i) for i, s in
                      enumerate(["AAA", "BBB", "SPY", "TEST"])])
    q = make_option_quotes()
    q["quote_time"] = (q["quote_time"] + pd.Timedelta(hours=15, minutes=59)).dt.tz_localize("America/New_York")
    with session_scope(eng) as s:
        svc = IngestService(s)
        for ds, df in (("daily_bars", bars), ("option_quotes", q)):
            svc.ingest(RawBatch(provider="test_vendor", dataset=ds, data=df, request={"test": True},
                                retrieved_at=when, point_in_time=True, source_label="synthetic test fixture"))
        create_snapshot(s, datetime(2026, 12, 15, tzinfo=UTC))
        aid = PaperLedger.open_account(s, "fixture", 100_000, benchmark="SPY")
        led = PaperLedger(s, aid, FramePriceSource(bars, label="synthetic test fixture"))
        led.create_order("AAA", 10, date(2024, 6, 3))
        for d in pd.bdate_range("2024-06-04", "2024-06-07"):
            led.process(d.date())
    yield URL
    eng.dispose()


def _page(name: str, url: str, click: bool) -> None:
    import importlib

    import streamlit as st

    from astra.dashboard import common

    st.session_state["db_url"] = url
    common.sidebar()
    importlib.import_module(f"astra.dashboard.views.{name}").render()
    _ = click


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(fixture_db, name):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_page, args=(name, fixture_db, False), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value


@pytest.mark.parametrize(("name", "label"), [("research", "Run study"), ("backtest", "Run backtest")])
def test_page_runs_its_computation(fixture_db, name, label):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_page, args=(name, fixture_db, True), default_timeout=180)
    at.run()
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) >= 1


def test_no_synthetic_data_without_label(fixture_db):
    with make_engine(fixture_db).connect() as c:
        labels = {r[0] for r in c.execute(text("select distinct source_label from ops.ingest_batch"))}
    assert labels == {"synthetic test fixture"}
    _ = np


def test_app_entry_point_uses_explicit_navigation(fixture_db, monkeypatch):
    """A ``pages/`` folder beside app.py makes Streamlit auto-discover modules and show blank pages."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import astra.dashboard as pkg

    assert not (Path(pkg.__file__).parent / "pages").exists()
    monkeypatch.setenv("ASTRA_DATABASE_URL", fixture_db)
    at = AppTest.from_file(str(Path(pkg.__file__).parent / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value == "Overview"
