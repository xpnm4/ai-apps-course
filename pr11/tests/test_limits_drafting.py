"""Обмеження частоти і перевірка чернетки."""

import pytest

from app import drafting, limits, samples


def test_sliding_window_honest_retry_after(monkeypatch):
    monkeypatch.setattr(limits, "PER_MINUTE", 3)
    for t in (0, 10, 20):
        limits.acquire("a", now=1000 + t)
    with pytest.raises(limits.RateLimited) as err:
        limits.acquire("a", now=1030.5)
    assert err.value.retry_after == 30  # найстаріше місце звільниться на 1060
    limits.acquire("b", now=1030.5)  # інший клієнт — свій лічильник
    with pytest.raises(limits.RateLimited):
        limits.acquire("a", now=1059.9)
    limits.acquire("a", now=1060.0)  # через указаний час — приймає


def test_rejected_request_is_not_counted(monkeypatch):
    monkeypatch.setattr(limits, "PER_MINUTE", 1)
    limits.acquire("a", now=0)
    for _ in range(5):
        with pytest.raises(limits.RateLimited):
            limits.acquire("a", now=30)
    limits.acquire("a", now=60)


def test_request_has_facts_as_list_and_quote():
    sample = samples.get("d01")
    req = drafting.build_request(sample)
    system, user = req.messages
    assert system["role"] == "system" and "ЛИШЕ на факти" in system["content"]
    assert "цитата" in user["content"] and "- Заявку на повернення R-5001" in user["content"]
    assert req.metadata["request_id"] == "d01" and req.metadata["fresh"] is False


def test_examples_pass_check():
    for sample in samples.all_samples():
        assert drafting.check(sample["reply_example"], sample) == [], sample["id"]


def test_check_warns():
    sample = samples.get("d01")
    warnings = drafting.check("Добрий день! Повернемо 1500 грн до 20.10.2026, ваш customer_id C-1003", sample)
    text = " ".join(warnings)
    assert "R-5001" in text and "1500" in text and "20.10.2026" in text and "customer_id" in text
    assert drafting.check("", sample) == ["Чернетка порожня."]
