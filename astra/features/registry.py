"""Feature registry.

A feature is a pure function of ONE security's history up to and including each row. It declares:
* ``lookback``: rows of history it needs before its first valid value (earlier values are NaN, never filled);
* ``lag``: extra sessions to wait before the value may be used (e.g. 1 for data published the next morning);
* ``inputs``: the columns it reads (validated before computing).

Technical features are scale-invariant (ratios, returns, oscillators) on purpose: back-adjusted prices are
rescaled every time a new split or dividend becomes known, and a scale-invariant feature gives the same value
whichever as-of adjustment was applied. That keeps features point-in-time even when computed on adjusted series.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from astra.core.hashing import hash_config

FeatureFn = Callable[..., pd.Series]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # technical | statistical | fundamental | options
    fn: FeatureFn
    inputs: tuple[str, ...]
    lookback: int
    lag: int = 0
    version: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    needs_benchmark: bool = False
    description: str = ""

    @property
    def key(self) -> str:
        return hash_config({"name": self.name, "version": self.version, "params": self.params, "lag": self.lag})


REGISTRY: dict[str, FeatureSpec] = {}


def register(spec: FeatureSpec) -> FeatureSpec:
    if spec.name in REGISTRY and REGISTRY[spec.name].key != spec.key:
        raise ValueError(f"Feature '{spec.name}' already registered with a different definition")
    REGISTRY[spec.name] = spec
    return spec


def get(names: list[str] | None = None, kind: str | None = None) -> list[FeatureSpec]:
    specs = list(REGISTRY.values()) if names is None else [REGISTRY[n] for n in names]
    return [s for s in specs if kind is None or s.kind == kind]
