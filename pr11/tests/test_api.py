"""Веб-рівень і фонові задачі: 202, формат помилок, 404/409/429,
скасування, кінцеві статуси."""

import time

from fastapi.testclient import TestClient

from app import jobs, limits
from app.main import app
from app.providers import mock
from tests.conftest import wait_terminal

client = TestClient(app)


def create(request_id="d01", who="t"):
    return client.post("/api/drafts", json={"request_id": request_id, "client": who})


def test_create_returns_202_and_finishes_done():
    r = create()
    assert r.status_code == 202 and r.json()["status"] in ("queued", "running")
    draft = wait_terminal(r.json()["draft_id"])
    assert draft.status == "done" and draft.attempts == 1 and draft.text
    snap = client.get(f"/api/drafts/{draft.draft_id}").json()
    assert snap["status"] == "done" and snap["elapsed"]["first_token"] is not None
    events = client.get(f"/api/drafts/{draft.draft_id}/events").text
    assert "event: delta" in events and "event: done" in events


def test_events_resume_from_last_event_id():
    draft = wait_terminal(create().json()["draft_id"])
    total = len(draft.events)
    tail = client.get(f"/api/drafts/{draft.draft_id}/events", headers={"Last-Event-ID": str(total - 1)}).text
    assert tail.count("id: ") == 1 and "event: done" in tail


def test_unknown_request_and_draft_are_404_in_one_format():
    r = create("nope")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["kind"] == "not_found" and err["retryable"] is False and err["request_id"]
    assert client.get("/api/drafts/zzz").status_code == 404
    assert client.get("/api/drafts/zzz/events").status_code == 404
    assert client.post("/api/drafts/zzz/cancel").json()["error"]["kind"] == "not_found"


def test_bad_body_is_400():
    r = client.post("/api/drafts", json={"client": "x"})
    assert r.status_code == 400 and r.json()["error"]["kind"] == "bad_request"


def test_rate_limit_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(limits, "PER_MINUTE", 2)
    ids = [create(who="burst").json()["draft_id"] for _ in range(2)]
    r = create(who="burst")
    assert r.status_code == 429
    assert 1 <= int(r.headers["Retry-After"]) <= 60
    assert r.json()["error"]["kind"] == "rate_limit" and r.json()["error"]["retryable"]
    assert create(who="other").status_code == 202
    for i in ids:
        wait_terminal(i)


def test_cancel_running_then_again(monkeypatch):
    monkeypatch.setattr(mock, "DELAY_MS", 50)
    draft_id = create().json()["draft_id"]
    while not jobs.get(draft_id).text:
        time.sleep(0.01)
    r = client.post(f"/api/drafts/{draft_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    kept = jobs.get(draft_id).text
    assert kept
    again = client.post(f"/api/drafts/{draft_id}/cancel")
    assert again.status_code == 409 and again.json()["error"]["kind"] == "conflict"
    time.sleep(0.4)  # потік уже мав би дописати, якби не перевіряв статус
    draft = jobs.get(draft_id)
    assert draft.status == "cancelled" and draft.text == kept
    assert [e["event"] for e in draft.events].count("cancelled") == 1
    assert "done" not in [e["event"] for e in draft.events]


def test_cancel_done_is_409():
    draft = wait_terminal(create().json()["draft_id"])
    r = client.post(f"/api/drafts/{draft.draft_id}/cancel")
    assert r.status_code == 409 and "done" in r.json()["error"]["message"]


def test_provider_failure_becomes_failed_with_error(monkeypatch):
    monkeypatch.setattr(mock, "FAILURE_RATE", 1.0)
    monkeypatch.setattr(mock, "FAILURE_KIND", "auth")
    draft = wait_terminal(create().json()["draft_id"])
    assert draft.status == "failed"
    r = create()
    draft = wait_terminal(r.json()["draft_id"])
    assert draft.error["kind"] == "auth" and draft.error["retryable"] is False
    # ідентифікатор HTTP-запиту, що замовив чернетку, — і в помилці
    assert draft.error["request_id"] == r.headers["X-Request-ID"]
    assert draft.error["cost"] == 0.0
    assert draft.attempts == 1


def test_unexpected_exception_never_leaves_running(monkeypatch):
    from app import gateway

    def boom(*a, **k):
        raise RuntimeError("bug")

    monkeypatch.setattr(gateway, "generate", boom)
    draft = wait_terminal(create().json()["draft_id"])
    assert draft.status == "failed" and draft.error["kind"] == "unknown"


def test_old_drafts_are_cleaned(monkeypatch):
    monkeypatch.setattr(jobs, "DRAFT_TTL", 0.0)
    first = wait_terminal(create().json()["draft_id"])
    time.sleep(0.01)
    wait_terminal(create().json()["draft_id"])
    assert jobs.get(first.draft_id) is None


def test_health_has_no_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key-123")
    body = client.get("/api/health").text
    assert "test-secret-key-123" not in body and "api_key" not in body
