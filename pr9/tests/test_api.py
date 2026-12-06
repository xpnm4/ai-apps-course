"""Коди відповідей веб-рівня без моделі."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm, store  # noqa: E402
from app.main import app  # noqa: E402
from shop import service  # noqa: E402
from test_workflow import R01, FakeModel  # noqa: E402

client = TestClient(app)


def test_request_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS_DIR", tmp_path)
    assert client.post("/api/requests", json={"customer_id": "C-1001", "text": "  "}).status_code == 400
    assert client.post("/api/requests", json={"customer_id": "C-9", "text": "Де 10458?"}).status_code == 400
    assert client.post("/api/requests", json={"customer_id": "C-1001"}).status_code == 400
    assert client.get("/api/runs/W-nope").status_code == 404
    assert client.post("/api/runs/W-nope/decision", json={"approve": True}).status_code == 404
    assert client.get("/api/runs/..%2F..%2F.env").status_code == 404


def test_second_decision_is_409(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(llm, "complete", FakeModel(R01))
    service.reset()
    run = client.post("/api/requests", json={"customer_id": "C-1003", "text": "поверніть пилосос з 10412"}).json()
    assert run["status"] == "awaiting_approval"
    queue = client.get("/api/runs", params={"status": "awaiting_approval"}).json()
    assert [r["run_id"] for r in queue] == [run["run_id"]]
    first = client.post(f"/api/runs/{run['run_id']}/decision", json={"approve": True})
    second = client.post(f"/api/runs/{run['run_id']}/decision", json={"approve": True})
    assert first.status_code == 200 and first.json()["status"] == "done"
    assert second.status_code == 409 and "вже не чекає" in second.json()["detail"]
    assert len(service.list_returns()) == 1


def test_model_failure_is_200_with_failed_state(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS_DIR", tmp_path)

    def boom(*a, **k):
        raise llm.LLMError("Модель не відповіла вчасно.", 504)
    monkeypatch.setattr(llm, "complete", boom)
    r = client.post("/api/requests", json={"customer_id": "C-1001", "text": "Де 10458?"})
    assert r.status_code == 200 and r.json()["status"] == "failed"
