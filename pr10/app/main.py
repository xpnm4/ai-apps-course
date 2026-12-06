"""Веб-рівень застосунку: сторінка помічника оператора і JSON-ендпоінти.

Цей файл не знає ані який провайдер відповідає, ані скільки було спроб,
ані в якому потоці йде генерація — усе це в `app/gateway.py`,
`app/providers/` і `app/jobs.py`. Тут вирішується інше: що застосунок
приймає від сторінки, що віддає їй і з яким HTTP-статусом, і як події
фонової роботи стають потоком server-sent events.

Запуск із папки pr10:

    uvicorn app.main:app

(без --reload: реєстр чернеток у памʼяті процесу)

Далі відкрийте http://127.0.0.1:8000
"""

import json
import logging
import math
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import gateway, jobs, limits, samples

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pr10.api")

app = FastAPI(title="Помічник оператора — ПР10")


class ApiError(Exception):
    """Помилка запиту до нашого API в єдиному форматі:
    `{"error": {"kind", "message", "retryable", "request_id"}}`."""

    def __init__(self, status: int, kind: str, message: str, *, retryable: bool = False,
                 headers: dict | None = None) -> None:
        super().__init__(message)
        self.status, self.kind, self.message, self.retryable = status, kind, message, retryable
        self.headers = headers or {}


def error_response(status: int, kind: str, message: str, retryable: bool = False,
                   headers: dict | None = None) -> JSONResponse:
    """`request_id` тут — номер HTTP-запиту для пошуку в журналі, не
    звернення клієнта."""
    request_id = uuid.uuid4().hex[:8]
    log.info("HTTP %d %s: %s [%s]", status, kind, message, request_id)
    body = {"error": {"kind": kind, "message": message, "retryable": retryable, "request_id": request_id}}
    return JSONResponse(body, status_code=status, headers=headers)


@app.exception_handler(ApiError)
async def on_api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status, exc.kind, exc.message, exc.retryable, exc.headers)


@app.exception_handler(RequestValidationError)
async def on_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    fields = ", ".join(".".join(str(p) for p in e.get("loc", [])[1:]) or "тіло" for e in exc.errors())
    return error_response(400, "bad_request", f"Невірний запит: перевірте поля {fields}.")


@app.exception_handler(StarletteHTTPException)
async def on_http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    kind = "not_found" if exc.status_code == 404 else "bad_request"
    message = "Такої адреси немає." if exc.status_code == 404 else str(exc.detail)
    return error_response(exc.status_code, kind, message)


@app.exception_handler(Exception)
async def on_unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.exception("непередбачений збій у %s", request.url.path)
    return error_response(500, "unknown", "Внутрішній збій застосунку. Спробуйте ще раз.", True)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class DraftIn(BaseModel):
    """Замовлення чернетки зі сторінки.

    `request_id` — яке звернення зі зразків. `client` — ідентифікатор
    клієнта сторінки для обмеження частоти; у справжньому застосунку
    його взяв би із сесії веб-рівень, а не сторінка.
    """

    request_id: str = Field(min_length=1, max_length=50)
    client: str = Field(default="anonymous", min_length=1, max_length=100)


def draft_to_dict(draft: jobs.Draft) -> dict:
    """Знімок чернетки для сторінки — без журналу подій."""
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    """Чинні налаштування — щоб сторінка показала, хто відповідає і які
    обмеження діють. Ключа тут немає."""
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    """Зразки звернень для вибору на сторінці."""
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    """Замовити чернетку. Повертає її стан одразу, не чекаючи на
    генерацію; далі сторінка слухає події.

    Невідоме звернення — 404, вичерпаний ліміт — 429 з `Retry-After`,
    збій запуску фонової роботи — 503; тіло помилки в єдиному форматі.
    Збій провайдера сюди не доходить — він стається пізніше, у фоні, і
    стає подією `error`, а не помилкою цього запиту.
    """
    sample = samples.get(payload.request_id)
    if sample is None:
        raise ApiError(404, "not_found", f"Звернення {payload.request_id} не знайдено.")
    try:
        limits.acquire(payload.client)
    except limits.RateLimited as exc:
        seconds = max(1, math.ceil(exc.retry_after))
        raise ApiError(429, "rate_limit", f"Забагато замовлень: не більше {limits.PER_MINUTE} за хвилину.",
                       retryable=True, headers={"Retry-After": str(seconds)}) from None
    try:
        draft = jobs.start(sample, payload.client)
    except Exception:  # noqa: BLE001
        log.exception("не вдалося запустити чернетку")
        raise ApiError(503, "unavailable", "Не вдалося запустити генерацію. Спробуйте ще раз.",
                       retryable=True) from None
    return draft_to_dict(draft)


def _draft_or_404(draft_id: str) -> jobs.Draft:
    draft = jobs.get(draft_id)
    if draft is None:
        raise ApiError(404, "not_found", f"Чернетку {draft_id} не знайдено.")
    return draft


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    """Останні чернетки, нові першими."""
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    """Знімок однієї чернетки. Невідомий номер — 404."""
    return draft_to_dict(_draft_or_404(draft_id))


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    """Потік подій чернетки у форматі server-sent events.

    Браузер при обриві зʼєднання перепідключається сам і надсилає
    заголовок `Last-Event-ID` — звідси продовжуємо, не повторюючи
    віддане. Порожній коментар раз на кілька секунд тримає зʼєднання
    живим; якщо клієнт відключився, спроба записати в нього завершує
    генератор.
    """
    _draft_or_404(draft_id)
    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    """Скасувати генерацію. Невідома чернетка — 404, уже завершена — 409."""
    try:
        return draft_to_dict(jobs.cancel(draft_id))
    except jobs.NotFound:
        raise ApiError(404, "not_found", f"Чернетку {draft_id} не знайдено.") from None
    except jobs.Conflict as exc:
        raise ApiError(409, "conflict", f"Чернетку вже не можна скасувати: вона в статусі {exc.status}.") from None
