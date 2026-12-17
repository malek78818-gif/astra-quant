from pathlib import Path

import pytest

from astra.config.settings import load_settings
from astra.core.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]


def test_default_config_loads():
    s = load_settings(ROOT / "config/default.yaml")
    assert s.paper_only is True
    assert s.providers["local_files"].enabled
    assert s.quality.stale_run_length == 5


def test_inline_secret_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("providers:\n  x:\n    kind: tiingo\n    api_key: abc123\n")
    with pytest.raises(ConfigError, match="environment variable"):
        load_settings(p)


def test_paper_only_cannot_be_disabled(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("paper_only: false\n")
    with pytest.raises(ConfigError, match="paper_only"):
        load_settings(p)


def test_unknown_keys_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("broker_url: http://example\n")
    with pytest.raises(ConfigError):
        load_settings(p)


def test_database_url_from_env(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("environment: test\n")
    monkeypatch.setenv("ASTRA_DATABASE_URL", "postgresql+psycopg://u:p@db:5432/x")
    assert load_settings(p).database_url.endswith("db:5432/x")


def test_api_key_read_from_env(monkeypatch):
    s = load_settings(ROOT / "config/default.yaml")
    monkeypatch.setenv("ASTRA_TIINGO_API_KEY", "k")
    assert s.providers["tiingo"].api_key("tiingo") == "k"
