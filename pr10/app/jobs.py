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
"""

import datetime
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway
from .providers.base import ProviderError

log = logging.getLogger("pr10.jobs")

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
    """

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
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


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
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
        if data.get("reset"):
            changes["text"] = ""
            first.clear()
        _update(draft, "status", data, **changes)

    try:
        request = drafting.build_request(sample)
        result = gateway.generate(request, on_delta, on_status, cancel)
        warnings = drafting.check(result.text, sample)
        total = round(time.monotonic() - started, 3)
        elapsed = {"first_token": round(first[0], 3) if first else None, "total": total}
        _update(draft, "done", {"text": result.text, "provider": result.provider, "model": result.model,
                                "usage": result.usage, "elapsed": elapsed, "attempts": result.attempts,
                                "fallback": result.fallback, "warnings": warnings},
                status="done", text=result.text, provider=result.provider, model=result.model,
                usage=result.usage, elapsed=elapsed, attempts=result.attempts, fallback=result.fallback,
                warnings=warnings)
        log.info("%s/%s: done, %s, спроб %d, %.2f с", draft.draft_id, draft.request_id, result.provider,
                 result.attempts, total)
    except ProviderError as exc:
        elapsed = {"first_token": round(first[0], 3) if first else None,
                   "total": round(time.monotonic() - started, 3)}
        if exc.kind == "cancelled":
            _update(draft, "cancelled", {}, status="cancelled", elapsed=elapsed)
            return
        error = {"kind": exc.kind, "message": exc.message, "retryable": exc.retryable}
        _update(draft, "error", error, status="failed", error=error, elapsed=elapsed,
                attempts=getattr(exc, "attempts", draft.attempts))
        log.warning("%s/%s: failed, %s: %s", draft.draft_id, draft.request_id, exc.kind, exc.detail or exc.message)
    except Exception as exc:  # noqa: BLE001 — чернетка не має лишитися running
        log.exception("%s/%s: непередбачений збій", draft.draft_id, draft.request_id)
        error = {"kind": "unknown", "message": "Непередбачений збій застосунку.", "retryable": True}
        _update(draft, "error", error, status="failed", error=error,
                elapsed={"total": round(time.monotonic() - started, 3)})
        del exc


def start(sample: dict, client: str) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у
    фоні. Повертає чернетку одразу — найімовірніше, ще `queued`.

    Потік на чернетку: робота здебільшого чекає на мережу, а скільки
    звертань до провайдера йде одночасно, обмежує шлюз (`MAX_CONCURRENT`),
    а не кількість потоків.
    """
    _cleanup()
    draft = new_draft(sample["id"], client)
    cancel_event = threading.Event()
    with _lock:
        _cancels[draft.draft_id] = cancel_event
    emit(draft, "status", {"status": "queued", "detail": "чернетку прийнято"})
    thread = threading.Thread(target=_work, args=(draft, sample, cancel_event), daemon=True,
                              name=f"draft-{draft.draft_id}")
    try:
        thread.start()
    except RuntimeError as exc:  # не вдалося створити потік
        error = {"kind": "unknown", "message": "Не вдалося запустити генерацію.", "retryable": True}
        _update(draft, "error", error, status="failed", error=error)
        log.error("%s: потік не стартував: %s", draft.draft_id, exc)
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
    log.info("%s/%s: скасовано", draft.draft_id, draft.request_id)
    return draft
