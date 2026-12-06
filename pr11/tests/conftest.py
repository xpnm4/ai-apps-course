"""Спільні налаштування тестів: підставний провайдер із короткими
затримками й таймаутами. Мережа й ключ не потрібні."""

import logging
import os
import sys
import tempfile
import threading
from pathlib import Path

import pytest

# Журнал тестів — у тимчасову папку, не в logs/ застосунку.
LOG_FILE = Path(tempfile.gettempdir()) / "pr11-tests" / "app.jsonl"
os.environ["LOG_FILE"] = str(LOG_FILE)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import budget, cache, gateway, jobs, limits, telemetry  # noqa: E402

# Тестовий клієнт пише кожен запит у журнал — нам потрібні лише наші записи.
for name in ("httpx", "httpx2"):
    logging.getLogger(name).setLevel(logging.WARNING)
from app.providers import mock  # noqa: E402


@pytest.fixture(autouse=True)
def fast(monkeypatch, tmp_path):
    monkeypatch.setattr(mock, "FIRST_DELAY_MS", 20)
    monkeypatch.setattr(mock, "DELAY_MS", 2)
    monkeypatch.setattr(mock, "FAILURE_RATE", 0.0)
    monkeypatch.setattr(mock, "RETRY_AFTER", 0.2)
    monkeypatch.setattr(gateway, "PROVIDER", "mock")
    monkeypatch.setattr(gateway, "FALLBACK", "none")
    monkeypatch.setattr(gateway, "TIMEOUT", 1.0)
    monkeypatch.setattr(gateway, "IDLE_TIMEOUT", 0.5)
    monkeypatch.setattr(gateway, "TOTAL_TIMEOUT", 5.0)
    monkeypatch.setattr(gateway, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(gateway, "BACKOFF_BASE", 0.01)
    monkeypatch.setattr(gateway, "BACKOFF_MAX", 0.05)
    monkeypatch.setattr(gateway, "MAX_CONCURRENT", 2)
    monkeypatch.setattr(gateway, "_slots", threading.BoundedSemaphore(2))
    monkeypatch.setattr(gateway, "_providers", {})
    # Кеш і бюджет — у тимчасових файлах кожного тесту. Кеш за
    # замовчуванням вимкнено: тести ПР10 замовляють те саме звернення
    # знову й знову і чекають справжніх спроб.
    monkeypatch.setattr(cache, "ENABLED", False)
    monkeypatch.setattr(cache, "CACHE_FILE", str(tmp_path / "cache.json"))
    monkeypatch.setattr(cache, "INFLIGHT_WAIT", 3.0)
    monkeypatch.setattr(cache, "_entries", None)
    monkeypatch.setattr(budget, "BUDGET_FILE", str(tmp_path / "budget.json"))
    monkeypatch.setattr(budget, "DAILY_USD", 100.0)
    monkeypatch.setattr(budget, "_state", None)
    monkeypatch.setattr(budget, "_reserved", 0.0)
    cache.clear()
    limits.reset()
    yield


class Collector:
    """Збирає те, що шлюз віддає назовні."""

    def __init__(self):
        self.deltas, self.statuses = [], []
        self.cancel = threading.Event()

    def on_delta(self, text):
        self.deltas.append(text)

    def on_status(self, data):
        self.statuses.append(data)


@pytest.fixture
def collector():
    return Collector()


def wait_terminal(draft_id, timeout=10):
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        draft = jobs.get(draft_id)
        if draft and draft.status in jobs.TERMINAL:
            return draft
        time.sleep(0.02)
    raise AssertionError(f"чернетка {draft_id} не завершилась за {timeout} с")
