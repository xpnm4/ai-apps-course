"""Веб-рівень застосунку: сторінка звернень, черга оператора і
JSON-ендпоінти.

Цей файл не знає ані які кроки є у workflow, ані як зберігається
стан, ані якою моделлю розібрано звернення — усе це в
`app/workflow.py`, `app/store.py` і `app/llm.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає їй і з яким
HTTP-статусом.

Для порівняння той самий текст звернення можна віддати агентові з ПР8
(`app/assistant.py`) — сторінка має перемикач способу обробки.

Запуск із папки pr9:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from dataclasses import asdict
from pathlib import Path
from typing import Literal

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from shop import service

from . import assistant, llm, store, workflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Звернення клієнтів — ПР9")
MAX_TEXT = 1000


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors():
        f = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{f}: {err.get('msg')}" if f else str(err.get("msg")))
    return JSONResponse(status_code=400, content={"detail": "Некоректний запит. " + "; ".join(parts)})

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class RequestIn(BaseModel):
    """Нове звернення зі сторінки.

    `customer_id` — клієнт, обраний на сторінці. Тут він заміняє вхід у
    кабінет: у справжньому застосунку веб-рівень узяв би його із сесії.
    `mode` — хто обробляє: `workflow` або `agent` (помічник із ПР8).
    """

    customer_id: str
    text: str
    mode: Literal["workflow", "agent"] = "workflow"


class DecisionIn(BaseModel):
    """Рішення оператора щодо дії, яка чекає підтвердження."""

    approve: bool
    comment: str = ""


def run_to_dict(run: workflow.Run) -> dict:
    """Перетворити стан звернення на те, що піде на сторінку."""
    data = asdict(run)
    data["mode"] = "workflow"
    data["limits"] = workflow.limits()
    return data


def answer_to_dict(result: assistant.Answer) -> dict:
    """Перетворити результат агента з ПР8 на те, що піде на сторінку.

    Якщо в ПР8 ви змінили склад `Answer` чи `ToolTrace`, перенесіть
    сюди й свою `answer_to_dict` з `pr8/app/main.py`.
    """
    return {
        "mode": "agent",
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers() -> list[dict]:
    """Клієнти, від імені яких можна «увійти» на сторінці."""
    return service.list_customers()


@app.post("/api/reset")
def api_reset() -> dict:
    """Повернути дані магазину до початкового стану: створені повернення
    й скасування зникають. Збережені звернення не зачіпаються — їх
    видаляйте з `RUNS_DIR` самі, якщо потрібно."""
    service.reset()
    return {"ok": True}


@app.post("/api/requests")
def api_create(payload: RequestIn) -> dict:
    """Прийняти звернення й обробити його обраним способом.

    Workflow повертає стан звернення (див. `run_to_dict`), агент —
    відповідь і журнал викликів, як у ПР8 (див. `answer_to_dict`).

    Порожній чи задовгий текст, невідомий клієнт - 400. Збій моделі чи
    сервісу у workflow - не помилка запиту: звернення доходить до стану
    stopped/failed і повертається з 200. У агента збій моделі - як у ПР8.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(400, "Порожнє звернення — напишіть, що сталося")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"Звернення задовге (більше {MAX_TEXT} символів)")
    if payload.customer_id not in {c["customer_id"] for c in service.list_customers()}:
        raise HTTPException(400, "Невідомий клієнт — оберіть клієнта на сторінці")
    if payload.mode == "agent":
        try:
            return answer_to_dict(assistant.answer(text, payload.customer_id))
        except llm.LLMError as exc:
            raise HTTPException(exc.status, exc.message) from exc
    # збої моделі й сервісу workflow сам доводить до стану failed - це 200
    return run_to_dict(workflow.start(text, payload.customer_id))


@app.get("/api/runs")
def api_runs(status: str | None = None) -> list[dict]:
    """Звернення, оброблені workflow, — усі або з певним статусом.

    Черга оператора на сторінці — це `?status=awaiting_approval`. Якщо
    ваш статус очікування називається інакше, змініть його в сторінці.
    """
    return [run_to_dict(run) for run in store.list_runs(status)]


@app.get("/api/runs/{run_id}")
def api_run(run_id: str) -> dict:
    """Стан одного звернення. Невідомий номер - 404."""
    run = store.load(run_id)
    if run is None:
        raise HTTPException(404, f"Звернення {run_id} не знайдено")
    return run_to_dict(run)


@app.post("/api/runs/{run_id}/decision")
def api_decision(run_id: str, payload: DecisionIn) -> dict:
    """Рішення оператора: підтвердити чи відхилити дію.

    Що робити з рішенням щодо звернення, яке не чекає підтвердження,
    уже підтверджене чи не існує, — вирішують workflow і цей ендпоінт.
    Невідоме звернення - 404; таке, що вже не чекає (друге підтвердження)
    чи саме зараз обробляється іншим запитом, - 409 з поясненням.
    """
    try:
        return run_to_dict(workflow.resume(run_id, payload.approve, payload.comment))
    except workflow.NotFound as exc:
        raise HTTPException(404, f"Звернення {run_id} не знайдено") from exc
    except workflow.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
