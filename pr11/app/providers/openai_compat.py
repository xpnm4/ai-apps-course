"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Його справа —
перетворити наш `Request` на виклик API, а відповідь і збої API — на
`Result`, `Chunk` і `ProviderError` з `base.py`. Що робити зі збоєм —
повторити, зачекати, перейти на запасний варіант — тут не вирішується:
це справа шлюзу.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* який виняток SDK у який `kind` перетворюється і який із них
  `retryable`: `APITimeoutError`, `RateLimitError` (429),
  `APIConnectionError`, `InternalServerError` (5xx),
  `AuthenticationError` (401), `BadRequestError` (400). Де взяти
  `Retry-After`, якщо провайдер його надіслав;
* таймаут: SDK приймає його при створенні клієнта і на окремий виклик
  (`with_options`). Що передавати — `LLM_TIMEOUT` на спробу чи щось
  інше — і хто рахує таймаут бездіяльності в streaming: SDK такого не
  вміє, це робиться у споживача фрагментів;
* `max_retries` SDK за замовчуванням не нульовий — SDK сам мовчки
  повторює деякі запити. Залишити це йому чи вимкнути й повторювати у
  шлюзі, де видно спроби, бюджет і запасний варіант;
* streaming: `stream=True` віддає обʼєкт, по якому йдуть фрагментами
  (`choices[0].delta.content`). Як закрити його, якщо споживач
  перестав читати (скасування, таймаут бездіяльності), і чи приходить
  `usage` в останньому фрагменті (`stream_options`), а якщо ні —
  що записати;
* що з відповіді потрапляє в `detail` для журналу, а що — у `message`
  для людини. Ключ і повний текст запиту — ні туди, ні туди.

Обробку збоїв із ПР3–ПР9 перенесіть сюди — але тепер вона не підіймає
власний `LLMError`, а зводить усе до `ProviderError`.
"""

import threading
import time
from typing import Iterator

import openai

from .base import Chunk, ProviderError, Request, Result


def _retry_after(exc: openai.APIStatusError) -> float | None:
    """Скільки чекати, якщо провайдер надіслав Retry-After (секунди)."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    value = response.headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _body_message(exc: Exception) -> str:
    """Текст помилки з тіла відповіді. Gemini кладе його в список:
    `[{"error": {"message": "..."}}]`, тож у `str(exc)` лише «Error code: 400»."""
    body = getattr(exc, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        body = body.get("error", body)
        if isinstance(body, dict):
            return str(body.get("message", ""))
    return ""


def _short(exc: Exception) -> str:
    """Подробиці для журналу: тип, статус і повідомлення провайдера. Ключа
    в них немає, але про всяк випадок ріжемо довжину."""
    extra = _body_message(exc)
    return f"{type(exc).__name__}: {str(exc)[:120]}{' — ' + extra[:200] if extra else ''}"


def to_provider_error(exc: Exception) -> ProviderError:
    """Звести виняток SDK до `ProviderError`."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError("timeout", "Модель не відповіла вчасно.", retryable=True, detail=_short(exc))
    if isinstance(exc, openai.RateLimitError):
        if "quota" in _body_message(exc).lower() and _retry_after(exc) is None:
            # Вичерпано квоту ключа (у Gemini — денну): за секунди вона не
            # відновиться, повтор лише витрачає час. Шлюз одразу перейде на
            # запасний варіант, якщо він є.
            return ProviderError("rate_limit", "Вичерпано квоту ключа доступу до моделі.",
                                 detail=_short(exc))
        return ProviderError("rate_limit", "Перевищено ліміт запитів до моделі.", retryable=True,
                             retry_after=_retry_after(exc), detail=_short(exc))
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError("unavailable", "Немає зʼєднання з моделлю.", retryable=True, detail=_short(exc))
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ProviderError("auth", "Ключ доступу до моделі невірний або протермінований.", detail=_short(exc))
    if isinstance(exc, openai.BadRequestError):
        # Gemini на невірний ключ відповідає 400 з «API key not valid».
        if "api key" in f"{exc} {_body_message(exc)}".lower():
            return ProviderError("auth", "Ключ доступу до моделі невірний або протермінований.", detail=_short(exc))
        return ProviderError("bad_request", "Модель не прийняла запит.", detail=_short(exc))
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return ProviderError("unavailable", "Модель тимчасово недоступна.", retryable=True,
                                 retry_after=_retry_after(exc), detail=_short(exc))
        if exc.status_code == 404:
            return ProviderError("bad_request", "Модель не знайдено.", detail=_short(exc))
        return ProviderError("bad_request", "Модель не прийняла запит.", detail=_short(exc))
    return ProviderError("unknown", "Непередбачений збій звертання до моделі.", detail=_short(exc))


def _usage(usage) -> dict | None:
    """Токени з відповіді SDK: вхід, вихід, разом і — якщо провайдер дав —
    скільки вхідних він узяв зі свого кешу prompt
    (`prompt_tokens_details.cached_tokens`). Gemini в OpenAI-сумісному
    режимі віддає usage лише в останньому фрагменті потоку і лише з
    `stream_options={"include_usage": True}` (перевірено check_env.py)."""
    if not usage:
        return None
    data = usage.model_dump(include={"prompt_tokens", "completion_tokens", "total_tokens"})
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached:
        data["prompt_tokens_details"] = {"cached_tokens": cached}
    return data


def _close_when(abort: threading.Event, stream) -> None:
    abort.wait()
    try:
        stream.close()
    except Exception:  # noqa: BLE001
        pass


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        # max_retries=0: повторює тільки шлюз — там видно спроби, бюджет і
        # запасний варіант. Інакше SDK мовчки робив би ще 2 спроби.
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key or "-", timeout=timeout, max_retries=0)

    def _args(self, request: Request) -> dict:
        return {"model": request.model or self.model, "messages": request.messages,
                "max_tokens": request.max_tokens, "temperature": request.temperature}

    def _client_for(self, request: Request):
        # Таймаут на спробу може задати шлюз (залишок бюджету менший).
        timeout = request.metadata.get("timeout")
        return self._client.with_options(timeout=timeout) if timeout else self._client

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        started = time.perf_counter()
        try:
            response = self._client_for(request).chat.completions.create(**self._args(request))
        except Exception as exc:  # noqa: BLE001 — назовні тільки ProviderError
            raise to_provider_error(exc) from None
        choice = response.choices[0] if response.choices else None
        usage = _usage(response.usage)
        return Result(text=(choice.message.content or "") if choice else "", provider=self.name,
                      model=response.model or request.model or self.model, usage=usage,
                      finish_reason=choice.finish_reason if choice else None,
                      elapsed=round(time.perf_counter() - started, 3))

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження.

        Якщо споживач перестав читати (скасування, таймаут бездіяльності),
        генератор закривається і `finally` закриває HTTP-зʼєднання.
        """
        stream = None
        try:
            stream = self._client_for(request).chat.completions.create(
                **self._args(request), stream=True, stream_options={"include_usage": True})
            abort = request.metadata.get("abort")
            if isinstance(abort, threading.Event):
                # Шлюз кинув спробу (таймаут бездіяльності, скасування), а
                # читач може висіти в читанні сокета: закриваємо зʼєднання
                # з іншого потоку, тоді читання одразу завершується.
                threading.Thread(target=_close_when, args=(abort, stream), daemon=True).start()
            for event in stream:
                usage = _usage(event.usage)
                choice = event.choices[0] if event.choices else None
                text = (choice.delta.content or "") if choice and choice.delta else ""
                finish = choice.finish_reason if choice else None
                if text or usage or finish:
                    yield Chunk(text=text, usage=usage, finish_reason=finish)
        except GeneratorExit:
            raise
        except Exception as exc:  # noqa: BLE001
            raise to_provider_error(exc) from None
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
