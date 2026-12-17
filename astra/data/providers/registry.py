"""Build provider instances from settings."""

from __future__ import annotations

from astra.config.settings import Settings
from astra.core.errors import ConfigError
from astra.data.providers.base import MarketDataProvider
from astra.data.providers.csv_provider import CsvFileProvider

# Network adapters arrive in milestone M3. Until then, enabling one is a configuration error,
# never a silent fallback to another source.
_PLANNED = {"tiingo", "sharadar", "thetadata", "orats", "massive", "databento", "sec_edgar"}


def build_providers(settings: Settings) -> dict[str, MarketDataProvider]:
    out: dict[str, MarketDataProvider] = {}
    for name, cfg in settings.providers.items():
        if not cfg.enabled:
            continue
        if cfg.kind == "csv":
            if not cfg.root:
                raise ConfigError(f"Provider '{name}': 'root' is required for kind=csv")
            out[name] = CsvFileProvider(name, cfg.root, cfg.source_label or "", cfg.point_in_time)
        elif cfg.kind in _PLANNED:
            raise ConfigError(f"Provider '{name}' (kind={cfg.kind}) is not implemented yet (milestone M3)")
        else:
            raise ConfigError(f"Provider '{name}': unknown kind '{cfg.kind}'")
    return out
