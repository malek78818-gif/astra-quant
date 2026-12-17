"""Typed configuration loaded from YAML, with secrets taken only from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from astra.core.errors import ConfigError

_SECRET_KEYS = {"api_key", "apikey", "token", "secret", "password"}


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    kind: str
    base_url: str | None = None
    rate_limit_per_min: int = Field(default=60, gt=0)
    datasets: list[str] = Field(default_factory=list)
    root: str | None = None  # for file-based providers
    source_label: str | None = None  # who produced the files (required for file providers)
    point_in_time: bool = False  # does the source carry availability timestamps?

    def api_key(self, name: str) -> str | None:
        """Secrets are read from ASTRA_<NAME>_API_KEY; never stored in config files."""
        return os.environ.get(f"ASTRA_{name.upper()}_API_KEY")


class QualityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stale_run_length: int = Field(default=5, ge=2)
    abnormal_return_mad_z: float = Field(default=10.0, gt=0)
    abnormal_return_min_abs: float = Field(default=0.25, gt=0)
    split_ratio_tolerance: float = Field(default=0.03, gt=0)
    max_relative_spread: float = Field(default=0.5, gt=0)
    adjustment_tolerance: float = Field(default=1e-4, gt=0)
    block_on_critical: bool = True


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str = "dev"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://astra:astra@localhost:5432/astra"
    data_root: str = "./var/data"
    calendar: str = "XNYS"
    paper_only: bool = True
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    quality: QualityConfig = Field(default_factory=QualityConfig)

    @field_validator("paper_only")
    @classmethod
    def _paper_only(cls, v: bool) -> bool:
        if not v:
            raise ValueError("Astra Quant is a simulation platform: paper_only cannot be disabled")
        return v


def _reject_inline_secrets(node: Any, path: str = "") -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k).lower() in _SECRET_KEYS and v not in (None, ""):
                raise ConfigError(
                    f"Secret '{path}{k}' found in config file. Put it in an environment variable instead."
                )
            _reject_inline_secrets(v, f"{path}{k}.")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _reject_inline_secrets(v, f"{path}{i}.")


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML (default: $ASTRA_CONFIG or config/default.yaml)."""
    p = Path(path or os.environ.get("ASTRA_CONFIG", "config/default.yaml"))
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")
    raw = yaml.safe_load(p.read_text()) or {}
    _reject_inline_secrets(raw)
    if url := os.environ.get("ASTRA_DATABASE_URL"):
        raw["database_url"] = url
    try:
        return Settings.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError -> ConfigError with context
        raise ConfigError(f"Invalid config {p}: {exc}") from exc
