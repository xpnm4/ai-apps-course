"""Веб-рівень: сторінка пошуку і JSON-ендпоінти.

Тут немає ні моделі, ні формату індексу - тільки виклики модулів
embeddings / index / keyword і перевірка того, що прийшло зі сторінки.

Індекс будується окремо: python ingest.py (з папки pr5).
Запуск:  uvicorn app.main:app --reload   ->  http://127.0.0.1:8000
"""

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MODES = ("semantic", "keyword", "both")
MAX_TOP_K = 50

# Аудиторія, для якої працює цей застосунок. Задається конфігурацією, а не
# сторінкою: клієнт не може сам зняти цей фільтр і побачити внутрішню
# інструкцію оператора. Порожнє значення - без обмеження (наприклад, для персоналу).
FORCED_AUDIENCE = os.getenv("SEARCH_AUDIENCE", "клієнти").strip()
# Якщо користувач не вибрав статус - показуємо тільки чинні документи,
# щоб архівна редакція правил не підсовувала стару суму доставки.
DEFAULT_STATUS = os.getenv("SEARCH_DEFAULT_STATUS", "чинний").strip()


class SearchRequest(BaseModel):
    query: str = ""
    mode: str = "both"
    top_k: int = index.DEFAULT_TOP_K
    filters: dict = {}
    threshold: float | None = None


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    # сторінка показує data.detail як текст, тому віддаю рядок, а не список помилок pydantic
    parts = []
    for err in exc.errors():
        field = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{field}: {err.get('msg')}" if field else str(err.get("msg")))
    return JSONResponse(status_code=400, content={"detail": "Некоректний запит. " + "; ".join(parts)})


@app.on_event("startup")
def load_indexes() -> None:
    app.state.index = None
    app.state.keyword_index = None
    app.state.hint = "індекс не збудовано — виконайте python ingest.py у папці pr5"
    try:
        idx = index.load()
    except index.IndexNotReady as exc:
        app.state.hint = str(exc)
        print(f"Індекс не завантажено: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - зіпсований файл не має валити старт
        app.state.hint = f"індекс не читається ({type(exc).__name__}) — перебудуйте: python ingest.py"
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")
        return

    # вектори різних моделей (і з префіксами / без) непорівнянні - перевіряю, чим збудовано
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
    embeddings.get_model()  # модель вантажиться один раз тут, а не на першому запиті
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


def effective_filters(user_filters: dict) -> dict:
    """Фільтри користувача + правила, які він не може змінити."""
    filters = {}
    for key, value in (user_filters or {}).items():
        if key not in index.FILTER_FIELDS:
            raise HTTPException(400, f"Невідоме поле фільтра «{key}». Можна: {', '.join(index.FILTER_FIELDS)}")
        if value is None or str(value).strip() == "":
            continue
        if not isinstance(value, (str, int, float)):
            raise HTTPException(400, f"Значення фільтра «{key}» має бути рядком")
        filters[key] = str(value).strip()
    if FORCED_AUDIENCE:
        filters["audience"] = FORCED_AUDIENCE  # перезаписую те, що прийшло зі сторінки
    if DEFAULT_STATUS and "status" not in filters:
        filters["status"] = DEFAULT_STATUS
    return filters


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    query = payload.query.strip()
    if not query:
        raise HTTPException(400, "Порожній запит — введіть, що шукати")
    if len(query) > 1000:
        raise HTTPException(400, "Запит задовгий (більше 1000 символів)")
    if payload.mode not in MODES:
        raise HTTPException(400, f"Невідомий режим «{payload.mode}». Можна: {', '.join(MODES)}")
    if not 1 <= payload.top_k <= MAX_TOP_K:
        raise HTTPException(400, f"top_k має бути від 1 до {MAX_TOP_K}")
    if payload.threshold is not None and not -1 <= payload.threshold <= 1:
        raise HTTPException(400, "Поріг має бути від -1 до 1 (це косинусна схожість)")

    idx = app.state.index
    if idx is None:
        raise HTTPException(503, "Пошук не готовий: " + app.state.hint)

    filters = effective_filters(payload.filters)
    threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD
    result: dict = {"query": query, "semantic": None, "keyword": None, "elapsed": {},
                    "filters": filters, "threshold": threshold}

    try:
        if payload.mode in ("semantic", "both"):
            # час семантичного пошуку включає кодування запиту - без нього пошук неможливий
            started = time.perf_counter()
            vector = embeddings.embed_query(query)
            hits = index.search(idx, vector, top_k=payload.top_k, filters=filters, threshold=threshold)
            result["elapsed"]["semantic"] = time.perf_counter() - started
            result["semantic"] = [hit_to_dict(h) for h in hits]

        if payload.mode in ("keyword", "both"):
            started = time.perf_counter()
            hits = keyword.search(app.state.keyword_index, query, top_k=payload.top_k, filters=filters)
            result["elapsed"]["keyword"] = time.perf_counter() - started
            result["keyword"] = [hit_to_dict(h) for h in hits]
    except index.FilterError as exc:
        raise HTTPException(400, str(exc)) from exc

    return result
