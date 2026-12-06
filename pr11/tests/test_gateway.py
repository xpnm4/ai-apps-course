"""Шлюз: таймаути, спроби, retry_after, бюджет, черга, запасний варіант,
скасування."""

import threading
import time

import pytest

from app import drafting, gateway, samples
from app.providers.base import Chunk, ProviderError
from app.providers.mock import MockProvider

SAMPLE = samples.get("d01")


def request(failure=None):
    req = drafting.build_request(SAMPLE)
    if failure:
        req.metadata["mock_failure"] = failure
    return req


def run(c, req=None):
    return gateway.generate(req or request(), c.on_delta, c.on_status, c.cancel)


class Flaky(MockProvider):
    """Збоїть перші `fails` спроб заданим видом, далі відповідає."""

    def __init__(self, kind, fails=1):
        self.kind, self.fails, self.calls = kind, fails, 0

    def stream(self, req):
        self.calls += 1
        if self.calls <= self.fails:
            req.metadata["mock_failure"] = self.kind
        else:
            req.metadata.pop("mock_failure", None)
        yield from super().stream(req)


def test_normal_draft_streams_in_pieces(collector):
    result = run(collector)
    assert result.text == SAMPLE["reply_example"]
    assert "".join(collector.deltas) == result.text
    assert len(collector.deltas) > 10
    assert result.attempts == 1 and not result.fallback
    assert result.usage["total_tokens"] > 0
    assert collector.statuses[0]["status"] == "running" and collector.statuses[0]["attempt"] == 1


def test_permanent_failure_makes_exactly_max_attempts(collector):
    with pytest.raises(ProviderError) as err:
        run(collector, request("unavailable"))
    assert err.value.kind == "unavailable" and err.value.retryable
    assert err.value.attempts == gateway.MAX_ATTEMPTS
    assert [s["attempt"] for s in collector.statuses if "pause" not in s] == [1, 2, 3]


def test_auth_is_not_retried(collector):
    with pytest.raises(ProviderError) as err:
        run(collector, request("auth"))
    assert err.value.kind == "auth" and not err.value.retryable
    assert err.value.attempts == 1


def test_retry_rescues_temporary_failure(collector):
    flaky = Flaky("unavailable", fails=1)
    gateway._providers["mock"] = flaky
    result = run(collector)
    assert result.attempts == 2 and flaky.calls == 2
    assert any("pause" in s for s in collector.statuses)


def test_attempt_timeout_fires_on_time(collector, monkeypatch):
    monkeypatch.setattr(gateway, "TIMEOUT", 0.3)
    monkeypatch.setattr(gateway, "MAX_ATTEMPTS", 2)
    started = time.monotonic()
    with pytest.raises(ProviderError) as err:
        run(collector, request("timeout"))
    elapsed = time.monotonic() - started
    assert err.value.kind == "timeout" and err.value.attempts == 2
    assert elapsed < 0.3 * 2 + 0.5  # не чекали «таймаут SDK» (timeout + 5 с)


def test_idle_timeout_after_first_chunk(collector, monkeypatch):
    from app.providers import mock
    monkeypatch.setattr(mock, "DELAY_MS", 800)
    monkeypatch.setattr(gateway, "IDLE_TIMEOUT", 0.2)
    monkeypatch.setattr(gateway, "MAX_ATTEMPTS", 1)
    with pytest.raises(ProviderError) as err:
        run(collector)
    assert err.value.kind == "timeout" and "замовкла" in err.value.message
    assert len(collector.deltas) == 1  # перший фрагмент був


def test_mid_stream_break_restarts_with_reset(collector):
    gateway._providers["mock"] = Flaky("mid_stream", fails=1)
    result = run(collector)
    assert result.attempts == 2
    resets = [s for s in collector.statuses if s.get("reset")]
    assert len(resets) == 1 and resets[0]["attempt"] == 2
    assert result.text == SAMPLE["reply_example"]  # без хвоста першої спроби


def test_retry_after_is_respected(collector):
    gateway._providers["mock"] = Flaky("rate_limit", fails=1)
    started = time.monotonic()
    result = run(collector)
    assert result.attempts == 2
    assert time.monotonic() - started >= 0.2
    assert [s["pause"] for s in collector.statuses if "pause" in s] == [0.2]


def test_retry_after_longer_than_budget_fails_at_once(collector, monkeypatch):
    from app.providers import mock
    monkeypatch.setattr(mock, "RETRY_AFTER", 30)
    started = time.monotonic()
    with pytest.raises(ProviderError) as err:
        run(collector, request("rate_limit"))
    assert err.value.kind == "rate_limit" and err.value.attempts == 1
    assert "не вміщується" in err.value.detail
    assert time.monotonic() - started < 1


def test_total_budget_stops_before_max_attempts(collector, monkeypatch):
    monkeypatch.setattr(gateway, "TIMEOUT", 0.4)
    monkeypatch.setattr(gateway, "TOTAL_TIMEOUT", 0.7)
    monkeypatch.setattr(gateway, "MAX_ATTEMPTS", 5)
    started = time.monotonic()
    with pytest.raises(ProviderError) as err:
        run(collector, request("timeout"))
    assert err.value.kind == "timeout"
    assert err.value.attempts == 2
    assert time.monotonic() - started < 1.0


def test_fallback_is_marked(collector, monkeypatch):
    gateway._providers["mock"] = Flaky("unavailable", fails=99)
    gateway._providers["mock2"] = MockProvider()
    monkeypatch.setattr(gateway, "FALLBACK", "mock2")
    result = run(collector)
    assert result.fallback and result.attempts == gateway.MAX_ATTEMPTS + 1
    assert collector.statuses[-1]["fallback"] is True


def test_no_key_gives_auth_error(collector, monkeypatch):
    monkeypatch.setattr(gateway, "PROVIDER", "openai")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ProviderError) as err:
        run(collector)
    assert err.value.kind == "auth" and "ключ" in err.value.message.lower()


def test_cancel_stops_stream(collector, monkeypatch):
    from app.providers import mock
    monkeypatch.setattr(mock, "DELAY_MS", 50)
    threading.Timer(0.3, collector.cancel.set).start()
    started = time.monotonic()
    with pytest.raises(ProviderError) as err:
        run(collector)
    assert err.value.kind == "cancelled"
    assert time.monotonic() - started < 0.6
    assert 0 < len(collector.deltas) < 20


def test_concurrency_limit_queues(monkeypatch):
    from tests.conftest import Collector
    monkeypatch.setattr(gateway, "_slots", threading.BoundedSemaphore(1))
    first, second = Collector(), Collector()
    t = threading.Thread(target=run, args=(first,))
    t.start()
    time.sleep(0.05)
    run(second)
    t.join()
    assert second.statuses[0]["status"] == "queued"
    assert "у черзі" in second.statuses[0]["detail"]


def test_empty_answer_is_an_error(collector):
    class Empty(MockProvider):
        def stream(self, req):
            yield Chunk(text="", finish_reason="stop")

    gateway._providers["mock"] = Empty()
    with pytest.raises(ProviderError) as err:
        run(collector)
    assert err.value.kind == "unknown" and err.value.attempts == gateway.MAX_ATTEMPTS
