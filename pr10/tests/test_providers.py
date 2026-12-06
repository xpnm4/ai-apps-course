"""Класифікація збоїв SDK і підставний провайдер."""

import httpx
import openai
import pytest

from app.providers.base import Request
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatProvider, to_provider_error

REQ = httpx.Request("POST", "http://example.test/chat/completions")


def response(status, headers=None):
    return httpx.Response(status, headers=headers or {}, request=REQ)


@pytest.mark.parametrize("exc, kind, retryable", [
    (openai.APITimeoutError(request=REQ), "timeout", True),
    (openai.APIConnectionError(request=REQ), "unavailable", True),
    (openai.InternalServerError("boom", response=response(503), body=None), "unavailable", True),
    (openai.AuthenticationError("bad key", response=response(401), body=None), "auth", False),
    (openai.PermissionDeniedError("no", response=response(403), body=None), "auth", False),
    (openai.BadRequestError("API key not valid. Please pass a valid API key.", response=response(400), body=None),
     "auth", False),
    (openai.BadRequestError("bad", response=response(400), body=None), "bad_request", False),
    (openai.BadRequestError("Error code: 400", response=response(400),
                            body=[{"error": {"code": 400, "message": "Please pass a valid API key"}}]), "auth", False),
    (ValueError("x"), "unknown", False),
])
def test_sdk_errors_are_classified(exc, kind, retryable):
    err = to_provider_error(exc)
    assert (err.kind, err.retryable) == (kind, retryable)
    assert err.message and err.detail


def test_rate_limit_reads_retry_after():
    exc = openai.RateLimitError("slow down", response=response(429, {"retry-after": "7"}), body=None)
    err = to_provider_error(exc)
    assert err.kind == "rate_limit" and err.retryable and err.retry_after == 7


def test_key_never_in_error():
    key = "test-key-not-real-0000"
    provider = OpenAICompatProvider("http://127.0.0.1:9/", key, "m", timeout=0.5)
    with pytest.raises(Exception) as err:
        list(provider.stream(Request([{"role": "user", "content": "x"}], 10, 0)))
    assert err.value.kind in ("unavailable", "timeout") and err.value.retryable
    assert key not in err.value.message and key not in (err.value.detail or "")


def test_mock_text_by_request_id_and_unknown():
    mock = MockProvider()
    known = mock.complete(Request([{"role": "user", "content": "x"}], 10, 0, metadata={"request_id": "d03"}))
    assert "Оріон X2" in known.text and known.provider == "mock" and known.usage
    unknown = mock.complete(Request([{"role": "user", "content": "x"}], 10, 0, metadata={"request_id": "zz"}))
    assert "Сузірʼя" in unknown.text


def test_mock_mid_stream_breaks_after_chunks():
    mock = MockProvider()
    got = []
    with pytest.raises(Exception) as err:
        for chunk in mock.stream(Request([], 10, 0, metadata={"request_id": "d01", "mock_failure": "mid_stream"})):
            got.append(chunk)
    assert len(got) == 5 and err.value.kind == "unavailable" and err.value.retryable


def test_exhausted_quota_is_not_retried():
    exc = openai.RateLimitError("Error code: 429", response=response(429),
                                body=[{"error": {"message": "You exceeded your current quota"}}])
    err = to_provider_error(exc)
    assert err.kind == "rate_limit" and not err.retryable
