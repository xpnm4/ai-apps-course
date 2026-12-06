"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до
провайдера.

Решта застосунку не викликає провайдерів напряму. Вона каже шлюзу
«згенеруй» — і отримує або результат, або контрольовану помилку. Між
цими двома подіями шлюз робить те, що не повинен робити ані провайдер,
ані веб-рівень, ані фонова задача:

* обирає провайдера за конфігурацією (`LLM_PROVIDER`) і запасний
  варіант (`LLM_FALLBACK`);
* тримає таймаути: на спробу, на бездіяльність у streaming, на весь
  запит разом зі спробами;
* повторює спроби — лише ті збої, які має сенс повторювати, з
  наростаючою паузою й випадковою часткою, не більше `MAX_ATTEMPTS`
  і не довше за `TOTAL_TIMEOUT`;
* обмежує кількість одночасних звертань до провайдера на весь
  застосунок (`MAX_CONCURRENT`);
* перериває роботу, коли той, хто просив, передумав;
* повідомляє, що відбувається: яка спроба, який провайдер, чи це
  запасний варіант — щоб сторінка могла це показати.

Шлюз не знає, що саме генерується (чернетка відповіді чи щось інше) і
звідки прийшов запит (сторінка, тест, скрипт). Він знає лише
`providers.base`.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* три таймаути — на спробу, на бездіяльність, на весь запит. Який
  ловить що, і що стається, коли спливає кожен із них посеред
  streaming, коли частину тексту вже віддано;
* які `kind` повторювати, а які ні; що робити з `retry_after` від
  провайдера, якщо він більший за ваш бюджет часу;
* чи повторювати спробу після того, як перший фрагмент уже віддано
  споживачеві. Якщо так — як сказати йому «починаємо спочатку»;
* коли вмикати запасний варіант: після всіх спроб, після першої, одразу
  на певних видах збою? Що з результату має сказати, що він запасний;
* що означає `MAX_CONCURRENT`, коли місця немає: чекати (скільки?) чи
  відмовляти одразу — і як це відрізняється від обмеження частоти для
  клієнтів у `app/limits.py`;
* як передавати фрагменти й стан назовні: зворотний виклик, генератор,
  черга? Як дізнаватися про скасування між фрагментами й між спробами;
* що потрапляє в підсумок для журналу: спроби, провайдер, модель, час
  до першого фрагмента, загальний час, токени.
"""

import logging
import os
import queue
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

# Параметри генерації — спільні для всіх провайдерів.
MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут
    немає і бути не може."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": "mock-1" if PROVIDER == "mock" else MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "backoff_base": BACKOFF_BASE,
        "backoff_max": BACKOFF_MAX,
        "max_concurrent": MAX_CONCURRENT,
    }


log = logging.getLogger("pr10.gateway")

# Як часто перевіряти скасування, поки чекаємо фрагмент, місце чи паузу.
POLL = 0.1

# Місця до провайдера на весь застосунок. Тримається на час однієї
# спроби; на паузі між спробами місце звільняється для інших.
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
_waiting = 0
_waiting_lock = threading.Lock()
_providers: dict[str, Provider] = {}


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai` — з налаштувань доступу в
    `.env`, `mock` — підставний. Інша назва — та сама адреса й ключ, але
    інша модель (для запасного варіанту).

    Якщо доступ не налаштовано (немає ключа), підіймає `ProviderError`
    виду `auth` — так застосунок без ключа запускається, а помилка
    видна на чернетці.
    """
    if name in _providers:
        return _providers[name]
    if name == "mock":
        from .providers.mock import MockProvider
        provider: Provider = MockProvider()
    else:
        base_url, api_key = os.getenv("LLM_BASE_URL"), os.getenv("LLM_API_KEY")
        model = MODEL if name == "openai" else name
        if not (base_url and api_key and model):
            raise ProviderError("auth", "Доступ до моделі не налаштовано: немає адреси, ключа або назви моделі.",
                                detail="LLM_BASE_URL / LLM_API_KEY / LLM_MODEL порожні")
        from .providers.openai_compat import OpenAICompatProvider
        provider = OpenAICompatProvider(base_url, api_key, model, TIMEOUT)
    _providers[name] = provider
    return provider


@dataclass
class _Run:
    """Стан одного виклику generate: спільний для всіх спроб."""

    request_id: str
    cancel: threading.Event
    on_delta: Callable[[str], None]
    on_status: Callable[[dict], None]
    started: float = field(default_factory=time.monotonic)
    deadline: float = 0.0
    attempts: int = 0
    shown: bool = False          # чи віддано споживачеві текст, який доведеться прибрати
    pauses: list = field(default_factory=list)

    def left(self) -> float:
        return self.deadline - time.monotonic()

    def check(self) -> None:
        if self.cancel.is_set():
            raise ProviderError("cancelled", "Генерацію скасовано.")
        if self.left() <= 0:
            raise _total_timeout()


def _total_timeout() -> ProviderError:
    return ProviderError("timeout", f"Вичерпано загальний час на чернетку ({TOTAL_TIMEOUT:g} с).",
                         retryable=False, detail="total timeout")


def backoff(attempt: int) -> float:
    """Пауза після невдалої спроби `attempt`: base·2^(n-1), не більше max,
    помножене на випадкове 0.5–1.5, щоб повтори різних чернеток не
    збігалися в часі."""
    return min(BACKOFF_MAX, BACKOFF_BASE * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)


@contextmanager
def _slot(run: _Run, info: dict):
    """Зайняти місце до провайдера. Якщо місць немає — статус `queued` і
    чекання, але не довше за залишок бюджету і з перевіркою скасування."""
    global _waiting
    slots = _slots
    if not slots.acquire(blocking=False):
        with _waiting_lock:
            _waiting += 1
            ahead = _waiting
        run.on_status({**info, "status": "queued",
                       "detail": f"у черзі до моделі: зайнято {MAX_CONCURRENT} з {MAX_CONCURRENT}, "
                                 f"чекають {ahead}"})
        log.info("%s: у черзі (чекають %d)", run.request_id, ahead)
        waited = time.monotonic()
        try:
            while True:
                if run.cancel.is_set():
                    raise ProviderError("cancelled", "Генерацію скасовано.")
                left = run.left()
                if left <= 0:
                    raise ProviderError("timeout", f"Чернетка простояла в черзі до моделі весь відведений час "
                                                   f"({TOTAL_TIMEOUT:g} с).", detail="queue timeout")
                if slots.acquire(timeout=min(POLL, left)):
                    break
        finally:
            with _waiting_lock:
                _waiting -= 1
        log.info("%s: вийшла з черги через %.1f с", run.request_id, time.monotonic() - waited)
    try:
        yield
    finally:
        slots.release()


def _attempt(provider: Provider, request: Request, run: _Run) -> tuple[str, dict | None, str | None, float | None]:
    """Одна спроба в режимі streaming.

    Провайдера читає окремий потік-читач і кладе фрагменти в чергу, а
    тут ми чекаємо на чергу з таймаутом. Так таймаут спрацьовує вчасно,
    навіть якщо провайдер завис усередині читання. Таймаути:
    до першого фрагмента — LLM_TIMEOUT, між фрагментами —
    LLM_IDLE_TIMEOUT, і завжди не пізніше загального дедлайну.
    """
    abort = threading.Event()
    first_limit = min(TIMEOUT, max(run.left(), 0.01))
    req = replace(request, metadata={**request.metadata, "timeout": first_limit, "abort": abort})
    events: queue.Queue = queue.Queue()

    def reader() -> None:
        gen = None
        try:
            gen = provider.stream(req)
            for chunk in gen:
                if abort.is_set():
                    return
                events.put(("chunk", chunk))
            events.put(("end", None))
        except ProviderError as exc:
            events.put(("error", exc))
        except Exception as exc:  # noqa: BLE001 — назовні тільки ProviderError
            events.put(("error", ProviderError("unknown", "Непередбачений збій провайдера.",
                                               detail=f"{type(exc).__name__}: {str(exc)[:200]}")))
        finally:
            if gen is not None and hasattr(gen, "close"):
                try:
                    gen.close()
                except Exception:  # noqa: BLE001
                    pass

    threading.Thread(target=reader, daemon=True, name=f"reader-{run.request_id}").start()
    began = time.monotonic()
    last = None
    first = None
    parts: list[str] = []
    usage = finish = None
    try:
        while True:
            if run.cancel.is_set():
                raise ProviderError("cancelled", "Генерацію скасовано.")
            if last is None:
                limit_at, which = began + first_limit, "first"
            else:
                limit_at, which = last + IDLE_TIMEOUT, "idle"
            if run.deadline <= limit_at:
                limit_at, which = run.deadline, "total"
            left = limit_at - time.monotonic()
            if left <= 0:
                if which == "first":
                    raise ProviderError("timeout", f"Модель не почала відповідати за {first_limit:.0f} с.",
                                        retryable=True, detail="attempt timeout (до першого фрагмента)")
                if which == "idle":
                    raise ProviderError("timeout", f"Модель замовкла посеред відповіді більш ніж на "
                                                   f"{IDLE_TIMEOUT:g} с.", retryable=True, detail="idle timeout")
                raise _total_timeout()
            try:
                kind, item = events.get(timeout=min(POLL, left))
            except queue.Empty:
                continue
            if kind == "end":
                break
            if kind == "error":
                raise item
            last = time.monotonic()
            if item.text:
                if first is None:
                    first = last - began
                parts.append(item.text)
                run.shown = True
                run.on_delta(item.text)
            usage = item.usage or usage
            finish = item.finish_reason or finish
    finally:
        abort.set()  # читач і провайдер припиняють роботу, зʼєднання закривається
    text = "".join(parts)
    if not text.strip():
        raise ProviderError("unknown", "Модель повернула порожню відповідь.", retryable=True,
                            detail=f"empty, finish_reason={finish}")
    return text, usage, finish, first


def _try(provider: Provider, request: Request, run: _Run, max_attempts: int, fallback: bool) -> Result:
    """Спроби до одного провайдера: повторюються тільки `retryable`,
    з паузою backoff або `retry_after`, якщо він вміщується в бюджет."""
    model = getattr(provider, "model", None)
    info = {"provider": provider.name, "model": model, "fallback": fallback, "max_attempts": max_attempts}
    for n in range(1, max_attempts + 1):
        run.check()
        with _slot(run, {**info, "attempt": n}):
            run.check()
            run.attempts += 1
            status = {**info, "status": "running", "attempt": n, "attempts": run.attempts}
            if run.shown:
                status.update(reset=True, detail="попередня спроба обірвалася — текст прибрано, генеруємо заново")
                run.shown = False
            run.on_status(status)
            log.info("%s: спроба %d/%d, %s/%s%s", run.request_id, n, max_attempts, provider.name, model,
                     " (запасний)" if fallback else "")
            began = time.monotonic()
            try:
                text, usage, finish, first = _attempt(provider, request, run)
            except ProviderError as exc:
                error = exc
                log.warning("%s: спроба %d — %s, %s (%.1f с)", run.request_id, n, exc.kind,
                            exc.detail or exc.message, time.monotonic() - began)
            else:
                elapsed = time.monotonic() - run.started
                log.info("%s: готово, %s, спроб %d, перший фрагмент %.2f с, разом %.2f с, токени %s",
                         run.request_id, provider.name, run.attempts, first or 0, elapsed, usage)
                return Result(text=text, provider=provider.name, model=model or "", usage=usage,
                              finish_reason=finish, elapsed=round(elapsed, 3), attempts=run.attempts,
                              fallback=fallback, first_token=round(first, 3) if first is not None else None)
        # місце звільнено — пауза не займає його
        if error.kind == "cancelled" or not error.retryable or n == max_attempts:
            raise error
        if error.retry_after is not None:
            pause = error.retry_after
            if pause >= run.left():
                error.detail = f"{error.detail or ''}; retry_after {pause:g} с не вміщується в бюджет " \
                               f"(лишилось {max(run.left(), 0):.1f} с) — не чекаємо".lstrip("; ")
                log.warning("%s: %s", run.request_id, error.detail)
                raise error
        else:
            pause = backoff(n)
            if pause >= run.left():
                log.warning("%s: пауза %.1f с не вміщується в бюджет, більше не пробуємо", run.request_id, pause)
                raise error
        run.pauses.append(round(pause, 2))
        run.on_status({**info, "status": "running", "attempt": n, "attempts": run.attempts, "pause": round(pause, 2),
                       "detail": f"спроба {n} з {max_attempts}: {error.message} Повтор через {pause:.1f} с."})
        log.info("%s: пауза %.2f с%s", run.request_id, pause, " (retry_after)" if error.retry_after else "")
        if run.cancel.wait(pause):
            raise ProviderError("cancelled", "Генерацію скасовано.")
    raise ProviderError("unknown", "Спроби скінчилися.")  # сюди не доходимо


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], cancel: threading.Event) -> Result:
    """Згенерувати відповідь, дотримуючись таймаутів, спроб, обмеження
    одночасності й запасного варіанту.

    `on_delta` отримує кожен фрагмент тексту, `on_status` — зміни стану
    (`status` queued/running, `attempt`, `max_attempts`, `provider`,
    `fallback`, `detail`, `reset=True` — попередній текст треба прибрати,
    `pause` — секунд до наступної спроби). `cancel` — подія скасування:
    перевіряється між фрагментами, перед спробами, у черзі й на паузах.

    Повертає `Result` або підіймає `ProviderError` — уже остаточний,
    після всіх спроб і запасного варіанту. Інших винятків назовні не
    виходить.
    """
    run = _Run(request_id=str(request.metadata.get("request_id", "?")), cancel=cancel,
               on_delta=on_delta, on_status=on_status)
    run.deadline = run.started + TOTAL_TIMEOUT
    try:
        try:
            return _try(make_provider(PROVIDER), request, run, MAX_ATTEMPTS, fallback=False)
        except ProviderError as exc:
            error = exc
        if error.kind == "cancelled" or FALLBACK in ("", "none") or FALLBACK == PROVIDER:
            raise error
        if run.left() <= 0:
            log.warning("%s: на запасний варіант часу не лишилося", run.request_id)
            raise error
        log.warning("%s: основний провайдер не впорався (%s), запасний варіант %s",
                    run.request_id, error.kind, FALLBACK)
        try:
            return _try(make_provider(FALLBACK), request, run, 1, fallback=True)
        except ProviderError as fb:
            if fb.kind == "cancelled":
                raise
            log.warning("%s: запасний варіант теж не впорався: %s", run.request_id, fb.kind)
            error.detail = f"{error.detail or ''}; запасний {FALLBACK}: {fb.kind}".lstrip("; ")
            raise error
    except ProviderError as exc:
        exc.attempts = run.attempts
        raise
    except Exception as exc:  # noqa: BLE001 — назовні тільки ProviderError
        log.exception("%s: непередбачений збій шлюзу", run.request_id)
        error = ProviderError("unknown", "Непередбачений збій під час генерації.",
                              detail=f"{type(exc).__name__}: {str(exc)[:200]}")
        error.attempts = run.attempts
        raise error from None
