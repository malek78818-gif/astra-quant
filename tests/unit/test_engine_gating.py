from datetime import date

import pytest

from astra.core.errors import DataQualityError
from astra.core.types import QualityFlag
from astra.data.providers.csv_provider import CsvFileProvider
from astra.data.quality import Override, QualityEngine
from tests.conftest import make_bars


def _bad_report():
    df = make_bars()
    df.loc[12, "high"] = df.loc[12, "close"] * 0.9
    return QualityEngine().run("daily_bars", df)


def test_critical_issues_block_use():
    with pytest.raises(DataQualityError, match="ohlc_inconsistent") as ei:
        _bad_report().assert_usable()
    assert ei.value.issues


def test_override_must_be_explicit_and_is_recorded():
    rep = _bad_report()
    with pytest.raises(ValueError):
        Override(reason="", approved_by="amir")
    rep.assert_usable(Override(reason="vendor bar verified manually", approved_by="amir"))
    assert rep.summary()["overrides"] == ["vendor bar verified manually"]


def test_override_scoped_to_rules():
    rep = _bad_report()
    with pytest.raises(DataQualityError):
        rep.assert_usable(Override(reason="x", approved_by="y", rules=("stale_price",)))
    rep.assert_usable(Override(reason="x", approved_by="y", rules=("ohlc_inconsistent",)))


def test_run_batch_reports_missing_symbols_and_non_pit(tmp_path):
    (tmp_path / "daily_bars").mkdir()
    make_bars("AAA").to_csv(tmp_path / "daily_bars" / "AAA.csv", index=False)
    batch = CsvFileProvider("f", tmp_path, "test export").fetch_daily_bars(["AAA", "BBB"], date(2024, 1, 1),
                                                                            date(2024, 6, 30))
    rep = QualityEngine().run_batch(batch)
    r = {i.rule for i in rep.issues}
    assert {"requested_data_missing", "non_pit_source"} <= r
    assert (rep.data["quality_flags"] & int(QualityFlag.NON_PIT_SOURCE) != 0).all()
    assert rep.passed  # informational and warnings do not block


def test_empty_dataset_is_reported():
    import pandas as pd
    rep = QualityEngine().run("daily_bars", pd.DataFrame())
    assert [i.rule for i in rep.issues] == ["empty_dataset"]
