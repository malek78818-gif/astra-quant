"""PostgreSQL integration tests for ingestion, snapshots and point-in-time reads.

Run with ASTRA_TEST_DATABASE_URL pointing at a disposable database, e.g.
    ASTRA_TEST_DATABASE_URL=postgresql+psycopg://astra:astra@localhost:5432/astra_test pytest tests/integration
The database's schemas are dropped and recreated by these tests.
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select, text

from astra.core.errors import DataQualityError, LookAheadError
from astra.data.ingest import IngestService
from astra.data.pit_store import PointInTimeStore
from astra.data.providers.base import RawBatch
from astra.data.snapshot import create_snapshot, record_override
from astra.db import models as m
from astra.db.models import SCHEMAS
from astra.db.session import create_all, make_engine, session_scope
from tests.conftest import make_bars, make_option_quotes

URL = os.environ.get("ASTRA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="ASTRA_TEST_DATABASE_URL not set")

RETRIEVED = datetime(2026, 12, 1, tzinfo=UTC)
CUTOFF = datetime(2026, 12, 15, tzinfo=UTC)


@pytest.fixture
def engine():
    eng = make_engine(URL)  # type: ignore[arg-type]
    with eng.begin() as c:
        for s in SCHEMAS:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{s}" CASCADE'))
    create_all(eng)
    yield eng
    eng.dispose()


def batch(dataset, df, retrieved=RETRIEVED, pit=True, provider="test_vendor"):
    return RawBatch(provider=provider, dataset=dataset, data=df, request={"test": True}, retrieved_at=retrieved,
                    point_in_time=pit, source_label="synthetic test fixture")


def ny(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts, tz="America/New_York")


def snapshot(s, cutoff=CUTOFF):
    return PointInTimeStore(s, create_snapshot(s, cutoff).snapshot_id)


def test_ingest_stores_lineage_and_inferred_availability(engine):
    with session_scope(engine) as s:
        res = IngestService(s).ingest(batch("daily_bars", make_bars("AAA")))
        assert res.dq_status == "passed"
        row = s.execute(select(m.BarDaily).order_by(m.BarDaily.session_date)).scalars().first()
        assert row.provider == "test_vendor" and row.origin == "observed" and row.available_at_inferred
        # 2024-01-02 close 16:00 ET + 2h lag = 23:00 UTC
        assert row.available_at == datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
        b = s.get(m.IngestBatch, res.batch_id)
        assert b.row_count == len(make_bars()) and b.dq_status == "passed" and b.content_hash


def test_bar_not_visible_before_publication(engine):
    with session_scope(engine) as s:
        IngestService(s).ingest(batch("daily_bars", make_bars("AAA")))
        store = snapshot(s)
        before = store.bars(["AAA"], "2024-03-01", "2024-03-31", as_of=ny("2024-03-05 15:00"))
        assert before["session_date"].max() == pd.Timestamp("2024-03-04")
        after = store.bars(["AAA"], "2024-03-01", "2024-03-31", as_of=ny("2024-03-05 18:30"))
        assert after["session_date"].max() == pd.Timestamp("2024-03-05")


def test_corrections_are_versioned_not_overwritten(engine):
    bars = make_bars("AAA")
    d = bars.loc[40, "session_date"]
    fix = bars.iloc[[40]].copy()
    fix["close"] = fix["close"] * 1.01
    fix["high"] = np.maximum(fix["high"], fix["close"])
    fix["available_at"] = ny("2024-06-03 09:00")
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", bars))
        svc.ingest(batch("daily_bars", fix))
        store = snapshot(s)
        old = store.bars(["AAA"], d, d, as_of=ny("2024-05-31 12:00"))
        new = store.bars(["AAA"], d, d, as_of=ny("2024-06-04 12:00"))
        assert old["close"].iloc[0] == pytest.approx(bars.loc[40, "close"])
        assert new["close"].iloc[0] == pytest.approx(fix["close"].iloc[0])
        assert s.execute(text("select count(*) from market.bar_daily where session_date = :d"),
                         {"d": d.date()}).scalar() == 2


def test_split_applied_only_after_it_was_known(engine):
    bars = make_bars("AAA")
    for c in ("open", "high", "low", "close"):
        bars.loc[70:, c] = bars.loc[70:, c] / 2
    bars.loc[70:, "volume"] *= 2
    ex = bars.loc[70, "session_date"]
    ca = pd.DataFrame({"symbol": ["AAA"], "action_type": ["split"], "ex_date": [ex], "ratio": [2.0],
                       "amount": [np.nan], "announced_at": [ny("2024-03-20 08:00")]})
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", bars), corporate_actions=ca)
        svc.ingest(batch("corporate_actions", ca))
        store = snapshot(s)
        early = store.bars(["AAA"], "2024-01-01", "2024-03-15", as_of=ny("2024-03-15 20:00"), adjustment="split")
        assert np.allclose(early["adj_close"], early["close"])  # split not yet announced
        late = store.bars(["AAA"], "2024-01-01", "2024-06-28", as_of=ny("2024-06-28 20:00"), adjustment="split")
        pre = late[late["session_date"] < ex]
        assert np.allclose(pre["adj_close"], pre["close"] / 2)
        assert np.allclose(pre["adj_volume"], pre["volume"] * 2)


def test_blocked_batch_is_stored_but_cannot_enter_snapshot_without_override(engine):
    bars = make_bars("BAD")
    bars.loc[10, "high"] = bars.loc[10, "low"] * 0.5
    with session_scope(engine) as s:
        res = IngestService(s).ingest(batch("daily_bars", bars))
        assert res.dq_status == "blocked"
        assert s.execute(text("select count(*) from market.bar_daily")).scalar() == len(bars)
        flags = s.execute(text("select quality_flags from market.bar_daily where quality_flags <> 0")).scalars().all()
        assert len(flags) == 1
        with pytest.raises(DataQualityError, match="ohlc_inconsistent"):
            create_snapshot(s, CUTOFF)
        with pytest.raises(ValueError):
            record_override(s, res.batch_id, reason=" ", approved_by="amir")
        record_override(s, res.batch_id, reason="bar checked against exchange record", approved_by="amir")
        snap = create_snapshot(s, CUTOFF)
        assert res.batch_id in snap.batch_ids
        st = s.execute(text("select status from ops.dq_issue where severity='critical'")).scalars().all()
        assert st == ["overridden"]


def test_snapshot_cutoff_and_lookahead_guard(engine):
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", make_bars("AAA")))
        late = svc.ingest(batch("daily_bars", make_bars("LATE"), retrieved=datetime(2026, 12, 20, tzinfo=UTC)))
        snap = create_snapshot(s, CUTOFF)
        assert late.batch_id not in snap.batch_ids
        store = PointInTimeStore(s, snap.snapshot_id)
        assert store.bars(["LATE"], "2024-01-01", "2024-06-30", as_of=ny("2024-07-01")).empty
        with pytest.raises(LookAheadError):
            store.bars(["AAA"], "2024-01-01", "2024-06-30", as_of=datetime(2026, 12, 16, tzinfo=UTC))
        with pytest.raises(ValueError, match="timezone"):
            store.bars(["AAA"], "2024-01-01", "2024-06-30", as_of=datetime(2024, 7, 1))


def test_results_do_not_change_when_future_data_arrives(engine):
    """Leakage property: adding later-available data must not change any answer at an earlier as_of."""
    q = dict(symbols=["AAA"], start="2024-01-01", end="2024-06-30", as_of=ny("2024-04-01 12:00"),
             adjustment="total")
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", make_bars("AAA")))
        first = snapshot(s).bars(**q)
        fix = make_bars("AAA").iloc[[20]].assign(available_at=ny("2024-05-01 09:00"))
        fix["close"] *= 1.02
        fix["high"] = np.maximum(fix["high"], fix["close"])
        svc.ingest(batch("daily_bars", fix))
        ca = pd.DataFrame({"symbol": ["AAA"], "action_type": ["dividend"],
                           "ex_date": [pd.Timestamp("2024-03-15")], "ratio": [np.nan], "amount": [0.5],
                           "announced_at": [ny("2024-04-15 08:00")]})
        svc.ingest(batch("corporate_actions", ca))
        second = snapshot(s).bars(**q)
    pd.testing.assert_frame_equal(first.drop(columns=["ingest_batch_id"]),
                                  second.drop(columns=["ingest_batch_id"]))


def test_universe_includes_names_delisted_later(engine):
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", make_bars("AAA")))
        svc.ingest(batch("daily_bars", make_bars("GONE", end="2024-03-28", seed=3)))
        sid = s.execute(select(m.SymbolHistory.security_id).where(m.SymbolHistory.symbol == "GONE")).scalar_one()
        s.get(m.Security, sid).delisted_at = date(2024, 3, 29)
        store = snapshot(s)
        assert set(store.universe(ny("2024-02-01 20:00"))["symbol"]) == {"AAA", "GONE"}
        assert set(store.universe(ny("2024-05-01 20:00"))["symbol"]) == {"AAA"}
        assert store.bars(["GONE"], "2024-01-01", "2024-12-31", as_of=ny("2024-12-31 20:00"))[
            "session_date"].max() == pd.Timestamp("2024-03-28")


def test_fundamentals_restatement_invisible_until_filed(engine):
    f = pd.DataFrame({
        "symbol": ["AAA"] * 3,
        "fiscal_period": ["2023Q4", "2023Q4", "2024Q1"],
        "period_end": ["2023-12-31", "2023-12-31", "2024-03-31"],
        "line_item": ["revenue"] * 3,
        "value": [100.0, 95.0, 110.0],
        "filed_at": [ny("2024-02-10 16:05"), ny("2024-08-01 16:05"), ny("2024-05-05 16:05")],
        "restated": [False, True, False],
    })
    with session_scope(engine) as s:
        IngestService(s).ingest(batch("fundamentals", f))
        store = snapshot(s)
        assert store.fundamentals(["AAA"], ny("2024-02-09 12:00")).empty
        r = store.fundamentals(["AAA"], ny("2024-03-01 12:00"))
        assert r["value"].tolist() == [100.0]
        r = store.fundamentals(["AAA"], ny("2024-06-01 12:00"), latest_only=False).sort_values("fiscal_period")
        assert r["value"].tolist() == [100.0, 110.0]  # restatement of Q4 not yet filed
        r = store.fundamentals(["AAA"], ny("2024-09-01 12:00"), latest_only=False).sort_values("fiscal_period")
        assert r["value"].tolist() == [95.0, 110.0]


def test_option_chain_point_in_time(engine):
    q = make_option_quotes()
    q["quote_time"] = q["quote_time"] + pd.Timedelta(hours=15, minutes=59)
    q["quote_time"] = q["quote_time"].dt.tz_localize("America/New_York")
    with session_scope(engine) as s:
        IngestService(s).ingest(batch("option_quotes", q))
        store = snapshot(s)
        assert store.option_chain("TEST", ny("2024-03-05 15:00")).empty  # today's EOD snapshot not yet taken
        chain = store.option_chain("TEST", ny("2024-03-05 16:30"))
        assert len(chain) == 3 and (chain["origin"] == "observed").all()
        assert set(chain["option_right"]) == {"C", "P"}


def test_vendor_ids_separate_reused_tickers_and_reference_sync(engine):
    from astra.data.reference import apply_sharadar_tickers

    old = make_bars("ABC", start="2024-01-02", end="2024-02-29", seed=11).assign(vendor_id="111")
    new = make_bars("ABC", start="2024-05-01", end="2024-06-28", seed=12).assign(vendor_id="222")
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", old, provider="sharadar"))
        svc.ingest(batch("daily_bars", new, provider="sharadar"))
        ids = s.execute(text("select count(distinct security_id) from market.bar_daily")).scalar()
        assert ids == 2  # same ticker, two companies
        tickers = pd.DataFrame([
            {"permaticker": 111, "ticker": "ABC", "name": "Old ABC", "isdelisted": "Y", "category": "Domestic",
             "sector": "Energy", "industry": "Oil", "firstpricedate": "2024-01-02", "lastpricedate": "2024-02-29"},
            {"permaticker": 222, "ticker": "ABC", "name": "New ABC", "isdelisted": "N", "category": "Domestic",
             "sector": "Tech", "industry": "Software", "firstpricedate": "2024-05-01", "lastpricedate": "2024-06-28"},
        ])
        res = apply_sharadar_tickers(s, tickers, retrieved_at=RETRIEVED)
        assert res.delisted == 1
        store = snapshot(s)
        feb = store.universe(ny("2024-02-15 20:00"))
        jun = store.universe(ny("2024-06-15 20:00"))
        assert len(feb) == 1 and len(jun) == 1 and feb["security_id"].iloc[0] != jun["security_id"].iloc[0]
        a = store.bars(["ABC"], "2024-01-01", "2024-12-31", as_of=ny("2024-02-15 20:00"))
        assert a["session_date"].max() <= pd.Timestamp("2024-02-15")
        b = store.bars(["ABC"], "2024-01-01", "2024-12-31", as_of=ny("2024-06-28 20:00"))
        assert b["session_date"].min() == pd.Timestamp("2024-05-01")  # the new company only


def test_backtest_from_store_matches_frames_and_handles_split(engine):
    from astra.backtest import BacktestConfig, CostModel, MarketData, run_backtest
    from astra.backtest.data import market_data_from_store
    from astra.backtest.strategies import BuyAndHold

    bars = make_bars("AAA")
    for c in ("open", "high", "low", "close"):
        bars.loc[70:, c] = bars.loc[70:, c] / 2
    bars.loc[70:, "volume"] *= 2
    ex = bars.loc[70, "session_date"]
    ca = pd.DataFrame({"symbol": ["AAA"], "action_type": ["split"], "ex_date": [ex], "ratio": [2.0],
                       "amount": [np.nan], "announced_at": [ny("2024-03-20 08:00")]})
    with session_scope(engine) as s:
        svc = IngestService(s)
        svc.ingest(batch("daily_bars", bars), corporate_actions=ca)
        svc.ingest(batch("corporate_actions", ca))
        store = snapshot(s)
        d = market_data_from_store(store, "2024-01-02", "2024-06-28")
    assert d.data_source.startswith("snapshot:") and d.symbols == ["AAA"]
    ref = MarketData.from_frames(bars, ca, None, data_source="synthetic test fixture")
    free = CostModel(commission_per_share=0, min_commission=0, half_spread_bps=0, impact_coef=0,
                     max_participation=1e9)
    cfg = BacktestConfig(costs=free, rebalance_every=10_000)
    a = run_backtest(BuyAndHold(("AAA",)), d, cfg, start=25)
    b = run_backtest(BuyAndHold(("AAA",)), ref, cfg, start=25)
    np.testing.assert_allclose(a.equity.to_numpy(), b.equity.to_numpy(), rtol=1e-9)
    assert "split" in set(a.events["event"])


def test_option_chains_from_store_feed_the_options_backtest(engine):
    from astra.backtest.options_engine import UnderlyingData, chains_from_store, run_options_backtest
    from astra.options.strategies import long_call
    from tests.unit.test_options_backtest import Scripted

    q = make_option_quotes()
    q["quote_time"] = (q["quote_time"] + pd.Timedelta(hours=15, minutes=59)).dt.tz_localize("America/New_York")
    with session_scope(engine) as s:
        IngestService(s).ingest(batch("option_quotes", q))
        store = snapshot(s)
        days = pd.DatetimeIndex(sorted(q["quote_time"].dt.tz_localize(None).dt.normalize().unique()))
        chains = chains_from_store(store, "TEST", days)
    assert (chains["origin"] == "observed").all() and chains["quote_date"].nunique() == len(days)
    px = q.groupby(q["quote_time"].dt.tz_localize(None).dt.normalize())["underlying_price"].first()
    bars = pd.DataFrame({"open": px, "close": px})
    res = run_options_backtest(Scripted(long_call(100.0, date(2024, 4, 19))), chains, UnderlyingData(bars),
                               data_source="snapshot:test")
    assert res.fills["price"].iloc[0] == q[(q["right"] == "C") & (q["strike"] == 100)]["ask"].iloc[1]


def test_model_registry_round_trip_and_tamper_check(engine, tmp_path):
    from astra.core.errors import DataIntegrityError as DIE
    from astra.ml.models import build
    from astra.ml.registry import list_models, load_model, register_model, set_status

    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = (x["a"] > 0).astype(float)
    model = build("logistic", "classification").fit(x, y)
    with session_scope(engine) as s:
        mid = register_model(s, model, artifact_dir=tmp_path, name="test", model_kind="logistic",
                             task="classification", target="up_5", horizon=5, params={}, features=["a", "b"],
                             train_start=date(2020, 1, 1), train_end=date(2020, 12, 31),
                             data_source="synthetic test fixture", oos_metrics={"auc": 0.9})
        loaded, row = load_model(s, mid)
        np.testing.assert_allclose(loaded.predict_proba(x), model.predict_proba(x))
        assert row.status == "candidate" and len(row.artifact_sha256) == 64
        set_status(s, mid, "approved")
        assert list_models(s)["status"].iloc[0] == "approved"
        with open(row.artifact_path, "ab") as f:
            f.write(b"tampered")
        with pytest.raises(DIE):
            load_model(s, mid)
