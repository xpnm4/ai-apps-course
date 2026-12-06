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

ПР11. Шлюз ще й рахує і записує:

* журнал — `llm.attempt.start` і `llm.attempt` на кожну спробу,
  `llm.request` — підсумок на запит (`INFO` — штатно, `WARNING` —
  повтор, запасний варіант, відмова бюджету, `ERROR` — остаточний
  збій). Поля лише з білого списку `telemetry.ALLOWED`: ідентифікатори,
  числа, види збоїв. Тексту звернення, фактів і чернетки там немає;
* кеш — перед першою спробою. Влучання віддає текст одним фрагментом і
  нічого не коштує. Однаковий запит, що вже генерується, — другий чекає
  на перший (до `cache.INFLIGHT_WAIT`), а не платить вдруге. `fresh`
  оминає читання, але результат записує: нова чернетка замінює стару.
  Кешую лише результат основного провайдера з `finish_reason` stop —
  не запасний варіант і не обірване;
* бюджет — `budget.check` з резервом найбільшої можливої вартості перед
  кожною платною спробою (і запасним варіантом), `budget.record` після
  неї з фактичною вартістю. Вичерпано посеред чернетки — поточна спроба
  доходить до кінця, нових немає;
* вартість — `costs.estimate` після кожної спроби, й невдалої теж: якщо
  модель уже почала відповідати чи ми чекали до таймауту, вхід оплачено.
  Без `usage` — оцінка за довжиною тексту з позначкою `cost_estimated`.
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

from . import budget, cache, costs, telemetry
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


def _model_of(name: str) -> str | None:
    """Яка модель відповідає за провайдера з такою назвою."""
    if name == "mock":
        return "mock-1"
    return MODEL if name == "openai" else name


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут
    немає і бути не може."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": _model_of(PROVIDER),
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "backoff_base": BACKOFF_BASE,
        "backoff_max": BACKOFF_MAX,
        "max_concurrent": MAX_CONCURRENT,
    }


log = logging.getLogger("app.gateway")

# Як часто перевіряти скасування, поки чекаємо фрагмент, місце чи паузу.
POLL = 0.1

# Збої, за які провайдер не бере грошей: запит не прийнято або він не
# дійшов до моделі. Решта (таймаут, обрив посеред відповіді, скасування)
# — вхід, найімовірніше, оплачено.
_UNBILLED = {"auth", "bad_request", "rate_limit", "budget"}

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
        model = _model_of(name)
        if not (base_url and api_key and model):
            raise ProviderError("auth", "Доступ до моделі не налаштовано: немає адреси, ключа або назви моделі.",
                                detail="LLM_BASE_URL / LLM_API_KEY / LLM_MODEL порожні")
        from .providers.openai_compat import OpenAICompatProvider
        provider = OpenAICompatProvider(base_url, api_key, model, TIMEOUT)
    _providers[name] = provider
    return provider


def _prompt_text(request: Request) -> str:
    return "".join(str(m.get("content", "")) for m in request.messages)


def cache_key(request: Request) -> str:
    """Ключ кешу для запиту до основного провайдера."""
    return cache.make_key(request, str(request.metadata.get("prompt_version", "")),
                          provider=PROVIDER, model=_model_of(PROVIDER))


def expected_cost(request: Request) -> float:
    """Найбільша можлива вартість однієї спроби основного провайдера."""
    return costs.max_cost(_prompt_text(request), request.max_tokens, provider=PROVIDER)


def in_cache(request: Request) -> bool:
    """Чи віддасть шлюз цей запит із кешу (не чіпаючи лічильників)."""
    if not cache.ENABLED or request.metadata.get("fresh"):
        return False
    return cache.get(cache_key(request), count=False) is not None


@dataclass
class _Run:
    """Стан одного виклику generate: спільний для всіх спроб."""

    request: Request
    cancel: threading.Event
    on_delta: Callable[[str], None]
    on_status: Callable[[dict], None]
    ids: dict = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)
    deadline: float = 0.0
    attempts: int = 0
    shown: bool = False          # чи віддано споживачеві текст, який доведеться прибрати
    pauses: list = field(default_factory=list)
    queue_wait: float = 0.0
    cost: float = 0.0
    cost_estimated: bool = False
    last_cost: tuple = (None, False)   # вартість останньої вдалої спроби — її кладемо в кеш
    tokens_in: int = 0
    tokens_out: int = 0
    first_token: float | None = None

    @property
    def request_id(self) -> str:
        return str(self.ids.get("draft_id") or self.ids.get("sample_id") or "?")

    def left(self) -> float:
        return self.deadline - time.monotonic()

    def check(self) -> None:
        if self.cancel.is_set():
            raise ProviderError("cancelled", "Генерацію скасовано.")
        if self.left() <= 0:
            raise _total_timeout()

    def event(self, level: int, name: str, **fields) -> None:
        telemetry.event(log, level, name, **self.ids, **fields)

    def spend(self, cost: float | None, estimated: bool, usage: dict | None, tokens_in: int, tokens_out: int) -> None:
        self.cost = round(self.cost + (cost or 0.0), costs.DIGITS)
        self.cost_estimated = self.cost_estimated or estimated
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out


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
    чекання, але не довше за залишок бюджету і з перевіркою скасування.
    Віддає, скільки секунд чекали."""
    global _waiting
    slots = _slots
    waited = 0.0
    if not slots.acquire(blocking=False):
        with _waiting_lock:
            _waiting += 1
            ahead = _waiting
        run.on_status({**info, "status": "queued",
                       "detail": f"у черзі до моделі: зайнято {MAX_CONCURRENT} з {MAX_CONCURRENT}, "
                                 f"чекають {ahead}"})
        run.event(logging.INFO, "llm.queued", waiting=ahead, attempt=info.get("attempt"))
        began = time.monotonic()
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
            waited = round(time.monotonic() - began, 3)
            run.queue_wait = round(run.queue_wait + waited, 3)
    try:
        yield waited
    finally:
        slots.release()


def _attempt(provider: Provider, request: Request, run: _Run, got: dict) -> tuple[str, dict | None, str | None, float | None]:
    """Одна спроба в режимі streaming.

    Провайдера читає окремий потік-читач і кладе фрагменти в чергу, а
    тут ми чекаємо на чергу з таймаутом. Так таймаут спрацьовує вчасно,
    навіть якщо провайдер завис усередині читання. Таймаути:
    до першого фрагмента — LLM_TIMEOUT, між фрагментами —
    LLM_IDLE_TIMEOUT, і завжди не пізніше загального дедлайну.

    `got` збирає те, що встигло прийти (`parts`, `first`, `usage`), —
    з нього рахується вартість, якщо спроба обірвалася.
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
    parts: list[str] = got.setdefault("parts", [])
    finish = None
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
                if got.get("first") is None:
                    got["first"] = last - began
                parts.append(item.text)
                run.shown = True
                run.on_delta(item.text)
            got["usage"] = item.usage or got.get("usage")
            finish = item.finish_reason or finish
    finally:
        abort.set()  # читач і провайдер припиняють роботу, зʼєднання закривається
    text = "".join(parts)
    if not text.strip():
        raise ProviderError("unknown", "Модель повернула порожню відповідь.", retryable=True,
                            detail=f"empty, finish_reason={finish}")
    return text, got.get("usage"), finish, got.get("first")


def _tokens(usage: dict | None, prompt: str, text: str) -> tuple[int, int, int | None]:
    """Токени для журналу: з `usage`, а якщо його немає — оцінка."""
    if usage and usage.get("prompt_tokens") is not None:
        return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), \
            costs.cached_tokens(usage) or None
    return costs.tokens_from_text(prompt), costs.tokens_from_text(text), None


def _failed_cost(provider: Provider, model: str | None, error: ProviderError, got: dict,
                 prompt: str) -> tuple[float, bool, int, int]:
    """Скільки коштувала невдала спроба. Не прийнято провайдером —
    нічого; модель уже працювала — вхід і те, що встигло прийти."""
    text = "".join(got.get("parts", []))
    if error.kind in _UNBILLED or (error.kind == "unavailable" and not text and not got.get("usage")):
        return 0.0, False, 0, 0
    cost, estimated = costs.estimate(got.get("usage"), provider=provider.name, model=model, text=text, prompt=prompt)
    tokens_in, tokens_out, _ = _tokens(got.get("usage"), prompt, text)
    return cost or 0.0, estimated, tokens_in, tokens_out


def _budget_error(exc: budget.BudgetExceeded) -> ProviderError:
    return ProviderError("budget", exc.message(), retryable=False,
                         detail=f"spent {exc.spent:.6f} of {exc.limit:.2f}, resets {exc.resets_at}")


def _try(provider: Provider, request: Request, run: _Run, max_attempts: int, fallback: bool) -> Result:
    """Спроби до одного провайдера: повторюються тільки `retryable`,
    з паузою backoff або `retry_after`, якщо він вміщується в бюджет."""
    model = getattr(provider, "model", None)
    info = {"provider": provider.name, "model": model, "fallback": fallback, "max_attempts": max_attempts}
    prompt = _prompt_text(request)
    for n in range(1, max_attempts + 1):
        run.check()
        with _slot(run, {**info, "attempt": n}) as waited:
            run.check()
            try:
                reserved = budget.check(costs.max_cost(prompt, request.max_tokens, provider=provider.name))
            except budget.BudgetExceeded as exc:
                raise _budget_error(exc) from None
            run.attempts += 1
            status = {**info, "status": "running", "attempt": n, "attempts": run.attempts}
            if run.shown:
                status.update(reset=True, detail="попередня спроба обірвалася — текст прибрано, генеруємо заново")
                run.shown = False
            run.on_status(status)
            run.event(logging.INFO, "llm.attempt.start", attempt=run.attempts, max_attempts=max_attempts,
                      provider=provider.name, model=model, fallback=fallback, queue_wait=waited)
            began = time.monotonic()
            got: dict = {}
            try:
                text, usage, finish, first = _attempt(provider, request, run, got)
            except ProviderError as exc:
                error = exc
                cost, estimated, tokens_in, tokens_out = _failed_cost(provider, model, exc, got, prompt)
                if cost or estimated:
                    budget.record(cost, reserved)
                else:
                    budget.release(reserved)
                run.spend(cost, estimated, None, tokens_in, tokens_out)
                failed = {"duration": round(time.monotonic() - began, 3),
                          "first_token": round(got["first"], 3) if got.get("first") is not None else None,
                          "text_chars": len("".join(got.get("parts", []))), "tokens_in": tokens_in or None,
                          "tokens_out": tokens_out or None, "cost": cost, "cost_estimated": estimated}
            else:
                cost, estimated = costs.estimate(usage, provider=provider.name, model=model, text=text, prompt=prompt)
                budget.record(cost, reserved)
                tokens_in, tokens_out, cached_tokens = _tokens(usage, prompt, text)
                run.spend(cost, estimated, usage, tokens_in, tokens_out)
                run.last_cost = (cost, estimated)
                run.first_token = round(first, 3) if first is not None else None
                run.event(logging.INFO, "llm.attempt", attempt=run.attempts, provider=provider.name, model=model,
                          fallback=fallback, status="ok", duration=round(time.monotonic() - began, 3),
                          first_token=run.first_token, text_chars=len(text), finish_reason=finish,
                          tokens_in=tokens_in, tokens_out=tokens_out, cached_tokens=cached_tokens,
                          cost=cost, cost_estimated=estimated)
                elapsed = time.monotonic() - run.started
                return Result(text=text, provider=provider.name, model=model or "", usage=usage,
                              finish_reason=finish, elapsed=round(elapsed, 3), cost=run.cost,
                              cost_estimated=run.cost_estimated, attempts=run.attempts, fallback=fallback,
                              first_token=run.first_token)
        # місце звільнено — пауза не займає його
        pause = None
        give_up = None
        if error.kind == "cancelled" or not error.retryable or n == max_attempts:
            pass
        elif error.retry_after is not None:
            pause = error.retry_after
            if pause >= run.left():
                give_up = f"retry_after {pause:g} с не вміщується в бюджет (лишилось {max(run.left(), 0):.1f} с)"
                pause = None
        else:
            pause = backoff(n)
            if pause >= run.left():
                give_up = f"пауза {pause:.1f} с не вміщується в бюджет"
                pause = None
        if give_up:
            error.detail = f"{error.detail or ''}; {give_up} — не чекаємо".lstrip("; ")
        level = logging.INFO if error.kind == "cancelled" else logging.WARNING
        run.event(level, "llm.attempt", attempt=run.attempts, provider=provider.name, model=model, fallback=fallback,
                  status="error", kind=error.kind, retryable=error.retryable, detail=error.detail,
                  retry_in=round(pause, 2) if pause is not None else None, **failed)
        if pause is None:
            raise error
        run.pauses.append(round(pause, 2))
        run.on_status({**info, "status": "running", "attempt": n, "attempts": run.attempts, "pause": round(pause, 2),
                       "detail": f"спроба {n} з {max_attempts}: {error.message} Повтор через {pause:.1f} с."})
        if run.cancel.wait(pause):
            raise ProviderError("cancelled", "Генерацію скасовано.")
    raise ProviderError("unknown", "Спроби скінчилися.")  # сюди не доходимо


def _from_cache(key: str, run: _Run) -> tuple[Result | None, bool]:
    """Пошук у кеші з обʼєднанням однакових запитів у польоті.

    Повертає `(результат, False)` при влучанні, `(None, True)` — промах,
    і цей запит тепер «перший» (після генерації — `cache.release`),
    `(None, False)` — промах, але такий самий запит ще генерується довше
    за `INFLIGHT_WAIT`: ідемо до провайдера самі.
    """
    waited = 0.0
    while True:
        hit = cache.get(key, count=False)
        if hit is not None:
            cache.count("hits", saved=hit.cost)
            run.event(logging.INFO, "cache.hit", cache_key=key[:16], age=cache.age(key), saved_cost=hit.cost,
                      waited=round(waited, 3) if waited else None)
            return hit, False
        event = cache.claim(key)
        if event is None:
            cache.count("misses")
            run.event(logging.INFO, "cache.miss", cache_key=key[:16], waited=round(waited, 3) if waited else None)
            return None, True
        if waited == 0.0:
            run.on_status({"status": "queued", "detail": "така сама чернетка вже генерується — чекаємо на неї"})
            run.event(logging.INFO, "cache.wait", cache_key=key[:16])
        began = time.monotonic()
        limit = min(cache.INFLIGHT_WAIT - waited, run.left())
        while not event.is_set() and time.monotonic() - began < limit:
            if run.cancel.is_set():
                raise ProviderError("cancelled", "Генерацію скасовано.")
            event.wait(POLL)
        waited += time.monotonic() - began
        if not event.is_set():
            cache.count("misses")
            run.event(logging.WARNING, "cache.miss", cache_key=key[:16], waited=round(waited, 3),
                      detail="не дочекалися однакового запиту")
            return None, False


def _summary(run: _Run, level: int, status: str, result: Result | None = None,
             error: ProviderError | None = None, **extra) -> None:
    run.event(level, "llm.request", status=status, kind=error.kind if error else None,
              attempts=run.attempts, provider=result.provider if result else None,
              model=result.model if result else None, fallback=result.fallback if result else None,
              cached=bool(result and result.cached), first_token=run.first_token,
              duration=round(time.monotonic() - run.started, 3), queue_wait=run.queue_wait or None,
              tokens_in=run.tokens_in or None, tokens_out=run.tokens_out or None, cost=run.cost,
              cost_estimated=run.cost_estimated, **extra)


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], cancel: threading.Event) -> Result:
    """Згенерувати відповідь, дотримуючись таймаутів, спроб, обмеження
    одночасності, кешу, бюджету й запасного варіанту.

    `on_delta` отримує кожен фрагмент тексту, `on_status` — зміни стану
    (`status` queued/running, `attempt`, `max_attempts`, `provider`,
    `fallback`, `cached`, `detail`, `reset=True` — попередній текст треба
    прибрати, `pause` — секунд до наступної спроби). `cancel` — подія
    скасування: перевіряється між фрагментами, перед спробами, у черзі й
    на паузах.

    Повертає `Result` (з `cost`, `cost_estimated`, `cached`) або підіймає
    `ProviderError` — уже остаточний, після всіх спроб і запасного
    варіанту; у ньому теж `attempts`, `cost`, `cost_estimated`. Інших
    винятків назовні не виходить.
    """
    meta = request.metadata
    run = _Run(request=request, cancel=cancel, on_delta=on_delta, on_status=on_status,
               ids={"request_id": meta.get("http_request_id"), "draft_id": meta.get("draft_id"),
                    "sample_id": meta.get("request_id"), "client": meta.get("client"),
                    "prompt_version": meta.get("prompt_version")})
    run.deadline = run.started + TOTAL_TIMEOUT
    key = None
    leader = False
    try:
        try:
            if cache.ENABLED:
                key = cache_key(request)
                if meta.get("fresh"):
                    cache.count("bypassed")
                    run.event(logging.INFO, "cache.bypass", cache_key=key[:16], fresh=True)
                else:
                    hit, leader = _from_cache(key, run)
                    if hit is not None:
                        saved = hit.cost
                        on_status({"status": "running", "provider": hit.provider, "model": hit.model,
                                   "cached": True, "detail": "з кешу"})
                        on_delta(hit.text)
                        # usage не віддаємо: токенів цього разу не витрачено, і
                        # сторінка та replay.py не мають їх рахувати.
                        result = replace(hit, cost=0.0, cost_estimated=False, attempts=0, fallback=False,
                                         usage=None, first_token=0.0,
                                         elapsed=round(time.monotonic() - run.started, 3))
                        run.first_token = 0.0
                        _summary(run, logging.INFO, "ok", result, saved_cost=saved)
                        return result
            try:
                result = _try(make_provider(PROVIDER), request, run, MAX_ATTEMPTS, fallback=False)
            except ProviderError as exc:
                error = exc
            else:
                if key and result.finish_reason in (None, "stop"):
                    cost, estimated = run.last_cost
                    cache.put(key, replace(result, cost=cost, cost_estimated=estimated))
                    run.event(logging.INFO, "cache.store", cache_key=key[:16], fresh=bool(meta.get("fresh")) or None)
                _summary(run, logging.INFO, "ok", result)
                return result
            if error.kind in ("cancelled", "budget") or FALLBACK in ("", "none") or FALLBACK == PROVIDER:
                raise error
            if run.left() <= 0:
                run.event(logging.WARNING, "llm.fallback", kind=error.kind, detail="на запасний варіант часу не лишилося")
                raise error
            run.event(logging.WARNING, "llm.fallback", kind=error.kind, provider=FALLBACK, model=_model_of(FALLBACK))
            try:
                result = _try(make_provider(FALLBACK), request, run, 1, fallback=True)
            except ProviderError as fb:
                if fb.kind == "cancelled":
                    raise
                error.detail = f"{error.detail or ''}; запасний {FALLBACK}: {fb.kind}".lstrip("; ")
                raise error
            _summary(run, logging.WARNING, "ok", result)
            return result
        finally:
            if leader and key:
                cache.release(key)
    except ProviderError as exc:
        exc.attempts = run.attempts
        exc.cost = run.cost
        exc.cost_estimated = run.cost_estimated
        level = {"cancelled": logging.INFO, "budget": logging.WARNING}.get(exc.kind, logging.ERROR)
        _summary(run, level, "cancelled" if exc.kind == "cancelled" else "error", error=exc,
                 detail=exc.detail)
        raise
    except Exception as exc:  # noqa: BLE001 — назовні тільки ProviderError
        log.exception("llm.unexpected", extra={k: v for k, v in run.ids.items() if v is not None})
        error = ProviderError("unknown", "Непередбачений збій під час генерації.",
                              detail=f"{type(exc).__name__}: {str(exc)[:200]}")
        error.attempts = run.attempts
        error.cost = run.cost
        error.cost_estimated = run.cost_estimated
        raise error from None
