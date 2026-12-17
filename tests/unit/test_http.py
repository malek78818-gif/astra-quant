import httpx
import pytest

from astra.data.providers.http import HttpClient, ProviderHTTPError, RateLimiter, redact


def test_redact_hides_keys():
    assert redact("https://x/y?api_key=SECRET&a=1") == "https://x/y?api_key=***&a=1"


def test_rate_limiter_waits_when_window_full():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    rl = RateLimiter(2, clock=lambda: t[0], sleep=sleep)
    rl.acquire()
    t[0] = 1.0
    rl.acquire()
    t[0] = 2.0
    rl.acquire()  # third call inside the same minute must wait until the first falls out
    assert slept == [pytest.approx(58.0)]


def _client(handler, tmp_path=None, attempts=4):
    return HttpClient("vendor", "https://api.example", 1000, transport=httpx.MockTransport(handler),
                      sleep=lambda s: None, archive_root=tmp_path, max_attempts=attempts)


def test_retries_on_429_then_succeeds(tmp_path):
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) < 3:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json={"ok": True})

    c = _client(handler, tmp_path)
    raw = c.get("/t", {"api_key": "SECRET"})
    assert len(calls) == 3 and raw.status == 200
    assert "SECRET" not in raw.url and raw.archived_to and raw.archived_to.endswith(f"{raw.sha256}.json")


def test_client_errors_are_not_retried():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderHTTPError) as ei:
        _client(handler).get("/t", {"api_key": "SECRET"})
    assert len(calls) == 1 and ei.value.status == 401 and "SECRET" not in str(ei.value)


def test_gives_up_after_max_attempts():
    with pytest.raises(ProviderHTTPError):
        _client(lambda req: httpx.Response(503), attempts=2).get("/t", {})


def test_configure_logging_silences_url_logging_libraries():
    import logging

    from astra.core.logging import configure_logging

    configure_logging("DEBUG")
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING
