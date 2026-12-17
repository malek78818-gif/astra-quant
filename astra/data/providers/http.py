"""HTTP plumbing shared by network providers: rate limiting, retries, secret redaction, raw archiving.

Every raw response can be archived to ``<archive_root>/<provider>/<date>/<sha256>.<ext>`` so an ingest batch
can be traced back to the exact bytes the vendor returned.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from astra.core.errors import AstraError
from astra.core.hashing import hash_bytes
from astra.core.logging import get_logger

log = get_logger(__name__)
_SECRET_PARAM = re.compile(r"(api_key|apikey|token|key)=[^&]+", re.I)


class ProviderHTTPError(AstraError):
    """A provider request failed after retries. Never answered with substitute data."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def redact(url: str) -> str:
    return _SECRET_PARAM.sub(lambda m: f"{m.group(1)}=***", url)


class RateLimiter:
    """Sliding-window limiter: at most ``per_minute`` calls in any 60-second window."""

    def __init__(self, per_minute: int, clock: Any = time.monotonic, sleep: Any = time.sleep) -> None:
        self.per_minute = per_minute
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()
        self._clock = clock
        self._sleep = sleep

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= 60.0:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                wait = 60.0 - (now - self._calls[0])
                if wait > 0:
                    self._sleep(wait)
                now = self._clock()
                self._calls.popleft()
            self._calls.append(now)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, ProviderHTTPError):
        return exc.status is not None and (exc.status == 429 or exc.status >= 500)
    return isinstance(exc, httpx.TransportError)


@dataclass
class RawResponse:
    url: str  # redacted
    status: int
    content: bytes
    content_type: str
    retrieved_at: datetime
    sha256: str
    archived_to: str | None = None


@dataclass
class HttpClient:
    provider: str
    base_url: str
    rate_limit_per_min: int = 60
    timeout: float = 60.0
    max_attempts: int = 4
    archive_root: Path | None = None
    transport: httpx.BaseTransport | None = None  # injected in tests
    sleep: Any = time.sleep
    _client: httpx.Client = field(init=False)
    _limiter: RateLimiter = field(init=False)
    responses: list[RawResponse] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout, transport=self.transport)
        self._limiter = RateLimiter(self.rate_limit_per_min, sleep=self.sleep)

    def get(self, path: str, params: dict[str, Any]) -> RawResponse:
        retry = Retrying(stop=stop_after_attempt(self.max_attempts),
                         wait=wait_exponential(multiplier=1, max=30), retry=retry_if_exception(_retryable),
                         sleep=self.sleep, reraise=True)
        for attempt in retry:
            with attempt:
                return self._get_once(path, params)
        raise AssertionError("unreachable")  # pragma: no cover

    def _get_once(self, path: str, params: dict[str, Any]) -> RawResponse:
        self._limiter.acquire()
        resp = self._client.get(path, params=params)
        url = redact(str(resp.request.url))
        if resp.status_code >= 400:
            log.warning("provider_http_error", provider=self.provider, url=url, status=resp.status_code)
            raise ProviderHTTPError(f"{self.provider}: HTTP {resp.status_code} for {url}: {resp.text[:300]}",
                                    status=resp.status_code)
        raw = RawResponse(url=url, status=resp.status_code, content=resp.content,
                          content_type=resp.headers.get("content-type", ""), retrieved_at=datetime.now(UTC),
                          sha256=hash_bytes(resp.content))
        if self.archive_root is not None:
            ext = "json" if "json" in raw.content_type else "csv" if "csv" in raw.content_type else "bin"
            d = self.archive_root / self.provider / raw.retrieved_at.strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{raw.sha256}.{ext}"
            if not p.exists():
                p.write_bytes(raw.content)
            raw.archived_to = str(p)
        self.responses.append(raw)
        log.info("provider_http_ok", provider=self.provider, url=url, bytes=len(raw.content), sha256=raw.sha256)
        return raw

    def close(self) -> None:
        self._client.close()
