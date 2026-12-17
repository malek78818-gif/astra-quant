"""Build provider instances from settings."""

from __future__ import annotations

from pathlib import Path

from astra.config.settings import Settings
from astra.core.errors import ConfigError
from astra.data.providers.base import MarketDataProvider
from astra.data.providers.csv_provider import CsvFileProvider
from astra.data.providers.sharadar import SharadarProvider
from astra.data.providers.thetadata import ThetaDataProvider

# Network adapters arrive in milestone M3. Until then, enabling one is a configuration error,
# never a silent fallback to another source.
_PLANNED = {"tiingo", "orats", "massive", "databento", "sec_edgar"}


def build_providers(settings: Settings) -> dict[str, MarketDataProvider]:
    out: dict[str, MarketDataProvider] = {}
    archive = Path(settings.data_root) / "raw"
    for name, cfg in settings.providers.items():
        if not cfg.enabled:
            continue
        if cfg.kind == "csv":
            if not cfg.root:
                raise ConfigError(f"Provider '{name}': 'root' is required for kind=csv")
            out[name] = CsvFileProvider(name, cfg.root, cfg.source_label or "", cfg.point_in_time)
        elif cfg.kind == "sharadar":
            out[name] = SharadarProvider(cfg.api_key(name), base_url=cfg.base_url or "https://data.nasdaq.com/api/v3",
                                         rate_limit_per_min=cfg.rate_limit_per_min, archive_root=archive, name=name)
        elif cfg.kind == "thetadata":
            out[name] = ThetaDataProvider(base_url=cfg.base_url or "http://127.0.0.1:25503",
                                          rate_limit_per_min=cfg.rate_limit_per_min, archive_root=archive, name=name)
        elif cfg.kind in _PLANNED:
            raise ConfigError(
                f"Provider '{name}' (kind={cfg.kind}) is not implemented yet (not in the current plan's adapters)"
            )
        else:
            raise ConfigError(f"Provider '{name}': unknown kind '{cfg.kind}'")
    return out
