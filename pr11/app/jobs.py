"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

`POST /api/drafts` повертається одразу з номером чернетки, а робота
триває у фоні: сторінка дізнається про стан через потік подій
(`GET /api/drafts/{id}/events`) або знімок (`GET /api/drafts/{id}`) і
може скасувати її (`POST /api/drafts/{id}/cancel`). Так чернетка не
прив'язана до одного HTTP-зʼєднання: сторінку можна перезавантажити,
а потім відкрити ту саму чернетку й побачити все, що встигло статися.

Модуль не знає, як влаштований шлюз і що саме генерується; він знає
лише `Draft`, події і те, що робота виконується не в потоці запиту.

Що тут дано готовим — реєстр чернеток і події. `emit` додає подію до
журналу чернетки й будить тих, хто чекає; `subscribe` віддає події
від указаного номера і далі в міру надходження, доки чернетка не
дійде до кінцевого статусу. Веб-рівень перетворює це на
server-sent events; реалізація фонової роботи до цього не торкається.

Заготовки — `start` і `cancel`. Рішення з розділу 2 практичної роботи:

* у чому виконувати: потік на чернетку, пул потоків, asyncio-задача?
  Що обмежує кількість одночасних робіт — це чи шлюз;
* порядок дій у фоновій роботі: яку подію й який статус виставити
  спершу, що робити з фрагментами, що — з результатом і з помилкою.
  Жоден виняток не має лишити чернетку в стані `running`;
* скасування — спільне: фонова робота сама перевіряє прапорець між
  фрагментами й спробами. Хто його ставить, де він живе, що
  відбувається з текстом, який уже надіслано, і чи може скасована
  чернетка потім стати `done`, якщо потік завершився пізніше;
* `cancel` для чернетки, яка вже завершена чи не існує, — помилка якого
  роду і з яким HTTP-статусом;
* що буває зі старими чернетками: реєстр у памʼяті росте з кожною.
  Скільки тримати і коли прибирати.

Події, які розуміє сторінка (інші вона показує як є):

    status     {"status": "running", "attempt": 1, "provider": "openai",
                "fallback": false, "detail": "…"}
    delta      {"text": "…"}                      приріст тексту
    done       {"text": "…", "provider": "…", "model": "…",
                "usage": {...}, "elapsed": {...}, "attempts": 2,
                "fallback": false, "warnings": ["…"]}
    error      {"kind": "timeout", "message": "…", "retryable": true}
    cancelled  {}

Поля — відправна точка; змінюючи їх, змініть і сторінку.

ПР11:

* ідентифікатор HTTP-запиту, що замовив чернетку, береться з
  `telemetry.request_id_var` у `start`, зберігається в
  `Draft.http_request_id` і йде в `Request.metadata`; сама робота
  запускається в копії контексту (`contextvars.copy_context().run`), тож
  і записи без явного `request_id` його мають;
* журнал: `draft.created` (звернення, клієнт, fresh, довжина й хеш
  prompt), `draft.done` / `draft.failed` / `draft.cancelled` (спроб,
  провайдер, кеш, вартість, тривалість). Тексту чернетки немає;
* у `Draft`, знімку й події `done` — `cached`, `cost`, `cost_estimated`;
  у події `error` — ще й `request_id` (HTTP) і `cost`. Скасована чернетка
  теж отримує свою вартість: гроші за спробу вже витрачено.
"""

import contextvars
import datetime
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway, telemetry
from .providers.base import ProviderError

log = logging.getLogger("app.jobs")

# Скільки тримати завершені чернетки в памʼяті і скільки максимум.
DRAFT_TTL = float(os.getenv("DRAFT_TTL", "3600"))
MAX_DRAFTS = int(os.getenv("MAX_DRAFTS", "200"))

# Статуси, після яких подій більше не буде.
TERMINAL = {"done", "failed", "cancelled"}


@dataclass
class Draft:
    """Стан однієї чернетки — те, що зберігається в реєстрі і йде на
    сторінку як знімок.

    `status` — `queued`, `running`, `done`, `failed`, `cancelled`.
    `text` — накопичений текст. `attempts`, `provider`, `model`,
    `fallback` — звідки взявся результат. `error` — остаточна помилка,
    якщо є: `kind`, `message`, `retryable`. `elapsed` — секунди, наприклад
    `{"first_token": 0.8, "total": 4.1}`. `warnings` — зауваження до
    чернетки з `drafting.check`. `events` — журнал подій для потоку;
    у знімок на сторінку не входить.

    `request_id` — номер звернення (як у ПР10, на нього спирається
    сторінка); `http_request_id` — ідентифікатор HTTP-запиту, що
    замовив чернетку, — за ним шукати в журналі. `cost` — скільки
    коштувала чернетка разом з невдалими спробами, `cost_estimated` —
    чи це оцінка, `cached` — узято з кешу.
    """

    draft_id: str
    request_id: str
    client: str
    http_request_id: str | None = None
    fresh: bool = False
    prompt_version: str | None = None
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    cached: bool = False
    cost: float | None = None
    cost_estimated: bool = False
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_lock = threading.Lock()
_changed = threading.Condition(_lock)
_cancels: dict[str, threading.Event] = {}
_finished_at: dict[str, float] = {}


class NotFound(Exception):
    """Чернетки з таким номером немає (або її вже прибрано)."""


class Conflict(Exception):
    """Дія неможлива в поточному статусі чернетки."""

    def __init__(self, status: str) -> None:
        super().__init__(f"чернетка вже в статусі {status}")
        self.status = status


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str, http_request_id: str | None = None, fresh: bool = False) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  http_request_id=http_request_id, fresh=fresh, prompt_version=drafting.PROMPT_VERSION,
                  created_at=_now(), updated_at=_now())
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    """Чернетки, нові першими."""
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    """Додати подію до журналу чернетки й розбудити підписників.

    Статус і текст чернетки ця функція не змінює — це робить фонова
    робота разом із подією, під тим самим замком, якщо їй потрібна
    узгодженість між знімком і потоком.
    """
    with _changed:
        draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`.

    Спершу — ті, що вже є, потім — нові в міру надходження. Завершується,
    коли чернетка в кінцевому статусі й усі події віддано, або коли
    чернетки немає. Якщо подій немає довше за `heartbeat` секунд, віддає
    `None`: веб-рівень надсилає порожній коментар, щоб зʼєднання не
    закрив проксі і щоб помітити, що клієнт відключився.
    """
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _update(draft: Draft, event: str | None, data: dict | None = None, **changes) -> bool:
    """Змінити чернетку і додати подію атомарно, під одним замком.

    Якщо чернетка вже в кінцевому статусі (наприклад, її скасували, поки
    потік ще працював), нічого не змінює і повертає False — так
    скасована чернетка ніколи не стане `done`.
    """
    with _changed:
        if draft.status in TERMINAL:
            return False
        for key, value in changes.items():
            setattr(draft, key, value)
        if changes.get("status") in TERMINAL:
            _finished_at[draft.draft_id] = time.monotonic()
        if event:
            draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()
        return True


def _cleanup() -> None:
    """Прибрати завершені чернетки старші за DRAFT_TTL і найстаріші
    завершені понад MAX_DRAFTS. Ті, що ще виконуються, не чіпаємо."""
    now = time.monotonic()
    with _lock:
        old = [i for i, t in _finished_at.items() if now - t > DRAFT_TTL]
        extra = len(_order) - MAX_DRAFTS
        if extra > 0:
            finished = [i for i in reversed(_order) if i in _finished_at and i not in old]
            old += finished[:extra]
        for draft_id in old:
            _drafts.pop(draft_id, None)
            _cancels.pop(draft_id, None)
            _finished_at.pop(draft_id, None)
            if draft_id in _order:
                _order.remove(draft_id)


def _settle_cost(draft: Draft, cost: float | None, estimated: bool) -> None:
    """Вартість записується завжди, навіть якщо чернетку вже скасовано:
    гроші за спробу витрачено незалежно від того, чи потрібен результат."""
    with _changed:
        draft.cost = cost
        draft.cost_estimated = estimated
        _changed.notify_all()


def _log(draft: Draft, level: int, name: str, **fields) -> None:
    telemetry.event(log, level, name, request_id=draft.http_request_id, draft_id=draft.draft_id,
                    sample_id=draft.request_id, client=draft.client, **fields)


def _work(draft: Draft, sample: dict, cancel: threading.Event) -> None:
    """Фонова робота над однією чернеткою. Що б не сталося, чернетка
    закінчує в `done`, `failed` або `cancelled`."""
    started = time.monotonic()
    first: list[float] = []

    def on_delta(text: str) -> None:
        if not first:
            first.append(time.monotonic() - started)
        with _changed:
            if draft.status in TERMINAL:
                return
            draft.text += text
            draft.events.append({"id": len(draft.events) + 1, "event": "delta", "data": {"text": text}})
            draft.updated_at = _now()
            _changed.notify_all()

    def on_status(data: dict) -> None:
        changes = {"status": data.get("status", draft.status)}
        if data.get("attempts"):
            changes["attempts"] = data["attempts"]
        if data.get("provider"):
            changes.update(provider=data["provider"], model=data.get("model"), fallback=bool(data.get("fallback")))
        if data.get("cached"):
            changes["cached"] = True
        if data.get("reset"):
            changes["text"] = ""
            first.clear()
        _update(draft, "status", data, **changes)

    def elapsed() -> dict:
        return {"first_token": round(first[0], 3) if first else None, "total": round(time.monotonic() - started, 3)}

    try:
        request = drafting.build_request(sample, fresh=draft.fresh)
        request.metadata.update(draft_id=draft.draft_id, http_request_id=draft.http_request_id, client=draft.client)
        result = gateway.generate(request, on_delta, on_status, cancel)
        warnings = drafting.check(result.text, sample)
        spent = elapsed()
        _settle_cost(draft, result.cost, result.cost_estimated)
        finished = _update(draft, "done", {"text": result.text, "provider": result.provider, "model": result.model,
                                           "usage": result.usage, "elapsed": spent, "attempts": result.attempts,
                                           "fallback": result.fallback, "cached": result.cached, "cost": result.cost,
                                           "cost_estimated": result.cost_estimated, "warnings": warnings},
                           status="done", text=result.text, provider=result.provider, model=result.model,
                           usage=result.usage, elapsed=spent, attempts=result.attempts, fallback=result.fallback,
                           cached=result.cached, warnings=warnings)
        if finished:
            _log(draft, logging.INFO, "draft.done", status="done", attempts=result.attempts, provider=result.provider,
                 model=result.model, fallback=result.fallback, cached=result.cached, cost=result.cost,
                 cost_estimated=result.cost_estimated, first_token=spent["first_token"], duration=spent["total"],
                 text_chars=len(result.text), warnings=len(warnings))
        else:
            _log(draft, logging.INFO, "draft.cancelled", status="cancelled", attempts=result.attempts,
                 cost=result.cost, cost_estimated=result.cost_estimated, duration=spent["total"],
                 detail="генерація завершилася вже після скасування")
    except ProviderError as exc:
        spent = elapsed()
        cost, estimated = getattr(exc, "cost", None), bool(getattr(exc, "cost_estimated", False))
        attempts = getattr(exc, "attempts", draft.attempts)
        _settle_cost(draft, cost, estimated)
        if exc.kind == "cancelled":
            _update(draft, "cancelled", {}, status="cancelled", elapsed=spent)
            _log(draft, logging.INFO, "draft.cancelled", status="cancelled", attempts=attempts, cost=cost,
                 cost_estimated=estimated, duration=spent["total"], text_chars=len(draft.text))
            return
        error = {"kind": exc.kind, "message": exc.message, "retryable": exc.retryable,
                 "request_id": draft.http_request_id, "cost": cost, "cost_estimated": estimated}
        _update(draft, "error", error, status="failed", error=error, elapsed=spent, attempts=attempts)
        _log(draft, logging.WARNING, "draft.failed", status="failed", kind=exc.kind, retryable=exc.retryable,
             attempts=attempts, cost=cost, cost_estimated=estimated, duration=spent["total"],
             text_chars=len(draft.text))
    except Exception:  # noqa: BLE001 — чернетка не має лишитися running
        log.exception("draft.unexpected", extra={"request_id": draft.http_request_id, "draft_id": draft.draft_id})
        error = {"kind": "unknown", "message": "Непередбачений збій застосунку.", "retryable": True,
                 "request_id": draft.http_request_id}
        _update(draft, "error", error, status="failed", error=error, elapsed=elapsed())


def start(sample: dict, client: str, fresh: bool = False) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у
    фоні. Повертає чернетку одразу — найімовірніше, ще `queued`.
    `fresh` — оминути кеш (кнопка «Повторити»).

    Потік на чернетку: робота здебільшого чекає на мережу, а скільки
    звертань до провайдера йде одночасно, обмежує шлюз (`MAX_CONCURRENT`),
    а не кількість потоків.
    """
    _cleanup()
    draft = new_draft(sample["id"], client, telemetry.request_id_var.get(), fresh)
    cancel_event = threading.Event()
    with _lock:
        _cancels[draft.draft_id] = cancel_event
    emit(draft, "status", {"status": "queued", "detail": "чернетку прийнято"})
    _log(draft, logging.INFO, "draft.created", fresh=fresh, prompt_version=draft.prompt_version,
         **drafting.describe(drafting.build_request(sample)))
    # Копія контексту: у фоновому потоці request_id_var той самий, що в
    # HTTP-запиті, який замовив чернетку.
    context = contextvars.copy_context()
    thread = threading.Thread(target=context.run, args=(_work, draft, sample, cancel_event), daemon=True,
                              name=f"draft-{draft.draft_id}")
    try:
        thread.start()
    except RuntimeError as exc:  # не вдалося створити потік
        error = {"kind": "unknown", "message": "Не вдалося запустити генерацію.", "retryable": True,
                 "request_id": draft.http_request_id}
        _update(draft, "error", error, status="failed", error=error)
        _log(draft, logging.ERROR, "draft.failed", status="failed", kind="unknown", detail=str(exc))
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити фонову роботу зупинитися.

    Чернетка одразу стає `cancelled` (під замком), тож подальші фрагменти
    й результат потоку вже нічого не змінять; текст, що встиг прийти,
    лишається. Невідома чернетка — `NotFound` (404), уже завершена —
    `Conflict` (409).
    """
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise NotFound(draft_id)
        if draft.status in TERMINAL:
            raise Conflict(draft.status)
        event = _cancels.get(draft_id)
        if event:
            event.set()
        draft.status = "cancelled"
        _finished_at[draft_id] = time.monotonic()
        draft.events.append({"id": len(draft.events) + 1, "event": "cancelled",
                             "data": {"text_kept": bool(draft.text)}})
        draft.updated_at = _now()
        _changed.notify_all()
    _log(draft, logging.INFO, "draft.cancel_requested", status="cancelled", text_chars=len(draft.text))
    return draft
