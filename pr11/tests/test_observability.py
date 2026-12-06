"""ПР11: вартість, кеш, бюджет, журнал. Без мережі й ключа."""

import datetime
import json
import logging
import re
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import budget, cache, costs, drafting, gateway, jobs, samples, telemetry
from app.main import app
from app.providers import mock
from app.providers.base import ProviderError, Request, Result
from tests.conftest import LOG_FILE, wait_terminal

client = TestClient(app)
SAMPLE = samples.get("d01")


def create(request_id="d01", who="t", fresh=False):
    return client.post("/api/drafts", json={"request_id": request_id, "client": who, "fresh": fresh})


def generate(collector, sample=SAMPLE, fresh=False, **meta):
    req = drafting.build_request(sample, fresh=fresh)
    req.metadata.update(meta)
    return gateway.generate(req, collector.on_delta, collector.on_status, collector.cancel)


# ------------------------------------------------------------------ вартість

def test_cost_from_usage_uses_prices(monkeypatch):
    monkeypatch.setattr(costs, "PRICE_INPUT", 0.25)
    monkeypatch.setattr(costs, "PRICE_OUTPUT", 1.50)
    monkeypatch.setattr(costs, "PRICE_CACHED_INPUT", 0.025)
    cost, estimated = costs.estimate({"prompt_tokens": 1000, "completion_tokens": 200}, provider="openai")
    assert cost == pytest.approx((1000 * 0.25 + 200 * 1.50) / 1e6) and estimated is False
    cached = {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 800}}
    cost2, _ = costs.estimate(cached, provider="openai")
    assert cost2 == pytest.approx((200 * 0.25 + 800 * 0.025 + 200 * 1.50) / 1e6)


def test_cost_without_usage_is_estimate_by_text():
    cost, estimated = costs.estimate(None, provider="openai", text="а" * 250, prompt="б" * 1000)
    assert estimated is True
    assert cost == costs.price(400, 100)          # 2.5 символу на токен
    assert costs.estimate(None, provider="openai")[0] is None


def test_mock_not_billable(monkeypatch):
    monkeypatch.setattr(costs, "MOCK_BILLABLE", False)
    assert costs.estimate({"prompt_tokens": 10, "completion_tokens": 10}, provider="mock") == (0.0, False)
    assert costs.max_cost("x" * 100, 600, provider="mock") == 0.0


def test_result_has_cost_and_usage(collector):
    result = generate(collector)
    assert result.usage["prompt_tokens"] > 0 and result.cost > 0 and result.cost_estimated is False
    assert result.cached is False


def test_failed_attempts_are_paid_when_model_worked(collector):
    """Обрив посеред відповіді: usage не прийшов, вхід і отриманий текст —
    оцінка; 3 спроби — 3 оцінки в сумі."""
    with pytest.raises(ProviderError) as info:
        generate(collector, mock_failure="mid_stream")
    exc = info.value
    assert exc.attempts == 3 and exc.cost > 0 and exc.cost_estimated is True
    assert budget.status()["spent"] == pytest.approx(exc.cost, abs=1e-6)


def test_rejected_attempts_cost_nothing(collector):
    with pytest.raises(ProviderError) as info:
        generate(collector, mock_failure="auth")
    assert info.value.cost == 0.0 and budget.status()["spent"] == 0.0
    assert budget.status()["reserved"] == 0.0


# ------------------------------------------------------------------ кеш

def _req(**changes):
    req = drafting.build_request(SAMPLE)
    for k, v in changes.items():
        setattr(req, k, v)
    return req


def test_cache_key_changes_with_everything_that_matters():
    base = cache.make_key(_req(), "v1", provider="openai", model="m")
    assert base == cache.make_key(_req(), "v1", provider="openai", model="m")
    other_messages = _req()
    other_messages.messages = [*other_messages.messages[:-1], {"role": "user", "content": "інше"}]
    variants = [
        cache.make_key(_req(), "v2", provider="openai", model="m"),
        cache.make_key(_req(), "v1", provider="mock", model="m"),
        cache.make_key(_req(), "v1", provider="openai", model="m2"),
        cache.make_key(_req(temperature=0.9), "v1", provider="openai", model="m"),
        cache.make_key(_req(max_tokens=100), "v1", provider="openai", model="m"),
        cache.make_key(other_messages, "v1", provider="openai", model="m"),
    ]
    assert base not in variants and len(set(variants)) == len(variants)


def test_cache_key_ignores_client_draft_and_fresh():
    a = _req()
    b = _req()
    b.metadata.update(client="інший", draft_id="x", fresh=True, http_request_id="y")
    assert cache.make_key(a, "v1", provider="mock") == cache.make_key(b, "v1", provider="mock")


def test_prompt_version_has_hash_of_instruction():
    assert re.fullmatch(r".+-[0-9a-f]{8}", drafting.PROMPT_VERSION)


def test_ttl_and_file_survive(monkeypatch):
    monkeypatch.setattr(cache, "ENABLED", True)
    result = Result(text="t", provider="mock", model="mock-1", cost=0.001)
    cache.put("k", result)
    assert cache.get("k").text == "t"
    monkeypatch.setattr(cache, "_entries", None)              # «перезапуск»: читаємо з файлу
    assert cache.get("k").cached is True
    monkeypatch.setattr(cache, "TTL_SECONDS", 0.05)
    time.sleep(0.1)
    assert cache.get("k") is None and cache.stats()["entries"] == 0


def test_max_entries_drops_oldest(monkeypatch):
    monkeypatch.setattr(cache, "ENABLED", True)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 2)
    for k in "abc":
        cache.put(k, Result(text=k, provider="mock", model="m"))
        time.sleep(0.01)
    assert cache.get("a") is None and cache.get("c").text == "c"


def test_hit_is_free_and_marked(monkeypatch, collector):
    monkeypatch.setattr(cache, "ENABLED", True)
    first = generate(collector)
    spent = budget.status()["spent"]
    second_collector = type(collector)()
    second = generate(second_collector)
    assert second.cached is True and second.cost == 0.0 and second.text == first.text
    assert second_collector.deltas == [first.text]                       # текст одним шматком
    assert budget.status()["spent"] == spent
    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1 and stats["saved_usd"] == pytest.approx(first.cost)


def test_fresh_bypasses_read_but_writes(monkeypatch, collector):
    monkeypatch.setattr(cache, "ENABLED", True)
    generate(collector)
    again = generate(type(collector)(), fresh=True)
    assert again.cached is False and cache.stats()["bypassed"] == 1
    assert generate(type(collector)()).cached is True


def test_fallback_and_broken_results_not_cached(monkeypatch, collector):
    monkeypatch.setattr(cache, "ENABLED", True)
    monkeypatch.setattr(gateway, "FALLBACK", "mock")
    monkeypatch.setattr(gateway, "PROVIDER", "openai")
    monkeypatch.delenv("LLM_API_KEY", raising=False)               # openai без ключа → auth → запасний
    result = generate(collector)
    assert result.fallback is True and cache.stats()["entries"] == 0


def test_same_requests_in_flight_wait_for_first(monkeypatch):
    """Пʼять однакових одночасно: до провайдера йде один, решта чекають і
    беруть результат із кешу."""
    monkeypatch.setattr(cache, "ENABLED", True)
    monkeypatch.setattr(mock, "FIRST_DELAY_MS", 300)
    calls = []
    real = mock.MockProvider.stream

    def counting(self, request):
        calls.append(1)
        yield from real(self, request)

    monkeypatch.setattr(mock.MockProvider, "stream", counting)
    results = []

    def one():
        from tests.conftest import Collector
        results.append(generate(Collector()))

    threads = [threading.Thread(target=one) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 1
    assert sum(r.cached for r in results) == 4 and len({r.text for r in results}) == 1


# ------------------------------------------------------------------ бюджет

def test_budget_warns_once_and_then_refuses(monkeypatch, caplog):
    monkeypatch.setattr(budget, "DAILY_USD", 0.01)
    caplog.set_level(logging.INFO)
    budget.record(0.0085)
    budget.record(0.0001)
    warnings = [r for r in caplog.records if r.getMessage() == "budget.warning"]
    assert len(warnings) == 1 and budget.status()["warning"] is True
    budget.check(0.001)                                    # 0.0086 + 0.001 < 0.01 — ще можна
    with pytest.raises(budget.BudgetExceeded) as info:
        budget.check(0.001)                                # з резервом першого — уже ні
    assert info.value.resets_at.endswith(("+02:00", "+03:00"))
    assert info.value.seconds_left() > 0


def test_reserve_stops_two_concurrent_calls_on_remainder(monkeypatch):
    monkeypatch.setattr(budget, "DAILY_USD", 0.01)
    budget.record(0.007)
    reserved = budget.check(0.002)
    with pytest.raises(budget.BudgetExceeded):
        budget.check(0.002)
    budget.record(0.0005, reserved)                        # фактично дешевше — резерв знято
    budget.check(0.002)


def test_budget_survives_restart_and_resets_next_day(monkeypatch, tmp_path):
    budget.record(0.5)
    monkeypatch.setattr(budget, "_state", None)            # «перезапуск»
    assert budget.status()["spent"] == pytest.approx(0.5)
    data = json.loads((tmp_path / "budget.json").read_text(encoding="utf-8"))
    data["day"] = "2000-01-01"
    (tmp_path / "budget.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(budget, "_state", None)
    assert budget.status()["spent"] == 0.0 and budget.status()["day"] == budget._today()


def test_gateway_refuses_with_budget_kind(monkeypatch, collector):
    monkeypatch.setattr(budget, "DAILY_USD", 0.0001)
    with pytest.raises(ProviderError) as info:
        generate(collector)
    assert info.value.kind == "budget" and info.value.retryable is False and info.value.attempts == 0
    assert "Відновиться о 00:00" in info.value.message


def test_api_budget_429_but_cache_still_serves(monkeypatch):
    monkeypatch.setattr(cache, "ENABLED", True)
    done = wait_terminal(create().json()["draft_id"])
    assert done.status == "done" and done.cost > 0
    budget.reset(spent=100.0)                                       # ліміт тестів 100 $
    r = create(fresh=True)
    assert r.status_code == 429 and r.json()["error"]["kind"] == "budget"
    assert int(r.headers["Retry-After"]) > 0 and r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
    hit = wait_terminal(create().json()["draft_id"])                # з кешу — можна
    assert hit.status == "done" and hit.cached is True and hit.cost == 0.0
    assert client.get("/api/usage").json()["budget"]["exceeded"] is True


# ------------------------------------------------------------------ журнал

def _log_lines(since: int) -> list[dict]:
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = LOG_FILE.read_bytes()[since:].decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_log_has_no_secrets_and_no_personal_data(monkeypatch):
    fake_key = "test-" + "k" * 35
    monkeypatch.setenv("LLM_API_KEY", fake_key)
    monkeypatch.setattr(mock, "FAILURE_RATE", 0.3)
    since = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
    ids = []
    for sample in samples.all_samples():
        ids.append(create(sample["id"], who="log").json()["draft_id"])
    for draft_id in ids:
        wait_terminal(draft_id)
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = LOG_FILE.read_bytes()[since:].decode("utf-8")
    assert "llm.attempt" in text and "draft.done" in text
    forbidden = {fake_key}
    for sample in samples.all_samples():
        forbidden.add(sample["customer"])
        forbidden.update(sample["customer"].split())
        forbidden.update(re.findall(r"\d{5,}", " ".join(sample["facts"]) + sample["text"]))
        forbidden.update(re.findall(r"R-\d+", " ".join(sample["facts"])))
        forbidden.update(f[:30] for f in sample["facts"])
        forbidden.add(sample["text"][:30])
        forbidden.add(sample["reply_example"][:30])
    leaked = sorted(w for w in forbidden if w and w in text)
    assert leaked == []
    for record in _log_lines(since):
        assert "dropped" not in record
        assert set(record) - {"ts", "level", "logger", "event", "exc"} <= telemetry.ALLOWED


def test_every_draft_record_has_request_and_draft_id():
    since = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
    r = create(who="trace")
    draft = wait_terminal(r.json()["draft_id"])
    records = [x for x in _log_lines(since) if x.get("draft_id") == draft.draft_id]
    events = [x["event"] for x in records]
    assert events[0] == "draft.created" and "llm.attempt" in events and "llm.request" in events
    assert events[-1] == "draft.done"
    assert {x["request_id"] for x in records} == {r.headers["X-Request-ID"]}
    http = [x for x in _log_lines(since) if x["event"] == "http.request" and x.get("path") == "/api/drafts"]
    assert http and http[0]["request_id"] == r.headers["X-Request-ID"]


def test_incoming_request_id_is_kept_only_if_sane():
    good = client.get("/api/health", headers={"X-Request-ID": "trace-123"})
    assert good.headers["X-Request-ID"] == "trace-123"
    bad = client.get("/api/health", headers={"X-Request-ID": "a b\nc"})
    assert bad.headers["X-Request-ID"] != "a b\nc"


def test_event_helper_drops_unknown_fields(caplog):
    caplog.set_level(logging.INFO)
    telemetry.event(logging.getLogger("t"), logging.INFO, "x", draft_id="d", text="Ірина Бондар",
                    detail="key " + "Z" * 40)
    record = caplog.records[-1]
    assert not hasattr(record, "text") and record.dropped == ["text"]
    assert "Z" * 40 not in record.detail


def test_error_body_has_request_id_even_for_unexpected(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bang")

    monkeypatch.setattr(samples, "get", boom)
    r = TestClient(app, raise_server_exceptions=False).post("/api/drafts", json={"request_id": "d01"})
    assert r.status_code == 500 and r.json()["error"]["kind"] == "unknown"
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
    assert "bang" not in r.text


def test_usage_endpoint():
    data = client.get("/api/usage").json()
    assert {"spent", "limit", "remaining", "resets_at"} <= set(data["budget"])
    assert {"hits", "misses", "bypassed", "entries"} <= set(data["cache"])
    assert data["pricing"]["currency"] == "USD"
    health = client.get("/api/health").json()
    assert health["prompt_version"] == drafting.PROMPT_VERSION
