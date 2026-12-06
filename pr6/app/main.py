"""Веб-рівень: сторінка помічника і JSON-ендпоінти.

Не знає ні про пошук, ні про модель - тільки викликає rag.answer,
перевіряє вхід і вирішує, який HTTP-статус віддати.

Індекс будується окремо: python ingest.py (з папки pr6).
Запуск:  uvicorn app.main:app --reload   ->  http://127.0.0.1:8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword, llm, rag

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Помічник за базою знань — ПР6")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_QUESTION = 1000


class AskRequest(BaseModel):
    question: str = ""
    filters: dict = {}


def hit_to_dict(hit: index.Hit) -> dict:
    return {"score": hit.score, "text": hit.chunk.text, "source": hit.chunk.source, "metadata": hit.chunk.metadata}


def answer_to_dict(result: rag.Answer) -> dict:
    return {
        "answer": result.text,
        "found": result.found,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h) for h in result.retrieved],
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
        "checks": result.checks,
    }


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    # сторінка показує data.detail як текст - віддаю рядок
    parts = []
    for err in exc.errors():
        field = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{field}: {err.get('msg')}" if field else str(err.get("msg")))
    return JSONResponse(status_code=400, content={"detail": "Некоректний запит. " + "; ".join(parts)})


@app.on_event("startup")
def load_indexes() -> None:
    app.state.index = None
    app.state.keyword_index = None
    app.state.hint = "індекс не збудовано — виконайте python ingest.py у папці pr6"
    try:
        idx = index.load()
    except index.IndexNotReady as exc:
        app.state.hint = str(exc).replace("pr5", "pr6")
        print(f"Індекс не завантажено: {app.state.hint}")
        return
    except Exception as exc:  # noqa: BLE001 - зіпсований файл не має валити старт
        app.state.hint = f"індекс не читається ({type(exc).__name__}) — перебудуйте: python ingest.py"
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")
        return

    # вектори іншої моделі або без префіксів непорівнянні з запитом
    problem = None
    if idx.model_name != embeddings.MODEL_NAME:
        problem = f"індекс збудовано моделлю {idx.model_name}, а в налаштуваннях {embeddings.MODEL_NAME}"
    elif "prefixes" in idx.extra and bool(idx.extra["prefixes"]) != embeddings.USE_PREFIXES:
        problem = "індекс збудовано з іншим налаштуванням префіксів (EMBEDDING_PREFIXES)"
    if problem:
        app.state.hint = problem + " — перебудуйте: python ingest.py"
        print("Індекс не підходить:", problem)
        return

    app.state.index = idx
    app.state.keyword_index = keyword.build(idx.chunks)
    embeddings.get_model()  # модель ембедінгів вантажиться один раз при старті
    print(f"Індекс: {len(idx)} фрагментів, модель {idx.model_name}")


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": app.state.hint}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({c.source for c in idx.chunks}),
        "model": idx.model_name,
    }


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(400, "Порожнє питання — напишіть, що вас цікавить")
    if len(question) > MAX_QUESTION:
        raise HTTPException(400, f"Питання задовге (більше {MAX_QUESTION} символів)")
    if app.state.index is None:
        raise HTTPException(503, "Помічник не готовий: " + app.state.hint)

    try:
        result = rag.answer(question, app.state.index, app.state.keyword_index,
                            filters=payload.filters or None)
    except index.FilterError as exc:
        raise HTTPException(400, str(exc)) from exc
    except llm.LLMError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    return answer_to_dict(result)
