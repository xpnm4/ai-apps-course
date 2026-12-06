"""Веб-рівень: сторінка помічника і JSON-ендпоінти.

Не знає ні про інструменти, ні про модель - викликає assistant.answer.
Помилка інструмента (не знайдено, сервіс не відповів) - не помилка
запиту: модель отримує її як результат і пояснює клієнтові, тут це 200.
Помилки запиту: порожнє/задовге питання, невідомий клієнт - 400; збої
моделі - 429/502/503/504.

Запуск із папки pr8:  uvicorn app.main:app --reload  ->  http://127.0.0.1:8000
"""

import logging
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from shop import service

from . import assistant, llm, tools

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Помічник клієнта — ПР8")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_QUESTION = 1000


class AskRequest(BaseModel):
    """customer_id тут заміняє вхід у кабінет; у справжньому застосунку
    його брали б із сесії, а не з тіла запиту."""

    customer_id: str = ""
    question: str = ""


def answer_to_dict(result: assistant.Answer) -> dict:
    return {
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors():
        f = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{f}: {err.get('msg')}" if f else str(err.get("msg")))
    return JSONResponse(status_code=400, content={"detail": "Некоректний запит. " + "; ".join(parts)})


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers() -> list[dict]:
    return service.list_customers()


@app.get("/api/tools")
def api_tools() -> list[dict]:
    return tools.specs()


@app.post("/api/reset")
def api_reset() -> dict:
    service.reset()
    return {"ok": True}


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(400, "Порожнє питання — напишіть, що вас цікавить")
    if len(question) > MAX_QUESTION:
        raise HTTPException(400, f"Питання задовге (більше {MAX_QUESTION} символів)")
    if payload.customer_id not in {c["customer_id"] for c in service.list_customers()}:
        raise HTTPException(400, "Невідомий клієнт — оберіть клієнта на сторінці")
    try:
        result = assistant.answer(question, payload.customer_id)
    except llm.LLMError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    return answer_to_dict(result)
