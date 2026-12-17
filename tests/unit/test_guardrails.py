"""Non-negotiable guardrails: no brokerage SDKs, no order-routing code."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PACKAGES = {
    "alpaca", "alpaca-trade-api", "alpaca-py", "ib-insync", "ib_insync", "ibapi", "ib-async", "robin-stocks",
    "robin_stocks", "tda-api", "schwab-py", "tradier", "etrade", "ccxt", "tastytrade", "webull", "oandapyv20",
}
FORBIDDEN_IMPORT = re.compile(
    r"^\s*(?:import|from)\s+(alpaca|ib_insync|ibapi|ib_async|robin_stocks|tda|schwab|tradier|ccxt|tastytrade|webull)\b",
    re.M,
)


def _deps() -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = list(data["project"]["dependencies"])
    for extra in data["project"].get("optional-dependencies", {}).values():
        deps += extra
    return {re.split(r"[<>=!~\[ ;]", d, maxsplit=1)[0].lower() for d in deps}


def test_no_brokerage_dependencies():
    assert not (_deps() & FORBIDDEN_PACKAGES)


def test_no_brokerage_imports_in_source():
    offenders = [str(p) for p in (ROOT / "astra").rglob("*.py") if FORBIDDEN_IMPORT.search(p.read_text())]
    assert offenders == []


def test_no_order_routing_symbols():
    pattern = re.compile(r"\b(submit_order|place_order|send_order|route_order)\b")
    offenders = [str(p) for p in (ROOT / "astra").rglob("*.py") if pattern.search(p.read_text())]
    assert offenders == []
