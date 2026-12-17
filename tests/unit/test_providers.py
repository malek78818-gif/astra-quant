from datetime import date

import pandas as pd
import pytest

from astra.config.settings import ProviderConfig, Settings
from astra.core.errors import CapabilityNotSupported, ConfigError, DataIntegrityError
from astra.core.types import Capability
from astra.data.providers.base import BaseProvider, RawBatch
from astra.data.providers.csv_provider import CsvFileProvider
from astra.data.providers.registry import build_providers
from tests.conftest import make_bars


@pytest.fixture
def root(tmp_path):
    (tmp_path / "daily_bars").mkdir()
    make_bars("AAA").to_csv(tmp_path / "daily_bars" / "AAA.csv", index=False)
    return tmp_path


def test_csv_provider_stamps_lineage_and_reports_missing(root):
    p = CsvFileProvider("files", root, source_label="Vendor X export 2024-07-01")
    b = p.fetch_daily_bars(["AAA", "ZZZ"], date(2024, 2, 1), date(2024, 2, 29))
    assert b.missing == ["ZZZ"]
    assert set(b.data["symbol"]) == {"AAA"}
    assert b.data["session_date"].min() >= pd.Timestamp("2024-02-01")
    for col in ("provider", "provider_dataset", "retrieved_at", "ingest_batch_id", "origin"):
        assert col in b.data.columns
    assert (b.data["origin"] == "observed").all()
    lin = b.lineage()
    assert lin["source_label"] == "Vendor X export 2024-07-01" and lin["rows"] == len(b.data)


def test_missing_option_chain_is_reported_not_generated(root):
    p = CsvFileProvider("files", root, source_label="Vendor X")
    b = p.fetch_option_chain("AAA", date(2024, 3, 1))
    assert b.data.empty and b.missing == ["AAA@2024-03-01"]


def test_source_label_required(root):
    with pytest.raises(ConfigError):
        CsvFileProvider("files", root, source_label=" ")


def test_model_origin_rejected_in_provider_batch():
    df = make_bars().head(3).assign(origin="model")
    with pytest.raises(DataIntegrityError, match="observed"):
        RawBatch(provider="x", dataset="daily_bars", data=df, request={})


def test_schema_violation_raises_instead_of_dropping():
    df = make_bars().head(3).drop(columns=["volume"])
    with pytest.raises(DataIntegrityError, match="volume"):
        RawBatch(provider="x", dataset="daily_bars", data=df, request={})
    df = make_bars().head(3).astype({"close": object})
    df.loc[1, "close"] = "n/a"
    with pytest.raises(DataIntegrityError, match="non-numeric"):
        RawBatch(provider="x", dataset="daily_bars", data=df, request={})


def test_unsupported_capability_raises():
    class OnlyBars(BaseProvider):
        name = "only_bars"
        capabilities = frozenset({Capability.DAILY_BARS})

    with pytest.raises(CapabilityNotSupported):
        OnlyBars().fetch_option_chain("SPY", date(2024, 1, 2))


def test_registry_refuses_unimplemented_network_providers(tmp_path):
    s = Settings(providers={"t": ProviderConfig(enabled=True, kind="tiingo")})
    with pytest.raises(ConfigError, match="not in the current plan"):
        build_providers(s)
    s = Settings(providers={"f": ProviderConfig(enabled=True, kind="csv", root=str(tmp_path), source_label="v")})
    assert "f" in build_providers(s)
