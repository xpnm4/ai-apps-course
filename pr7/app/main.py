"""Веб-рівень: сторінка розбору рахунків і JSON-ендпоінти.

Не знає ні про зображення, ні про модель, ні про правила - викликає
extraction.process і вирішує, який HTTP-статус віддати:
порожній файл 400, завеликий 413, не зображення 415, замалий знімок і
відмова моделі 422, ліміт 429, ключ і невалідна відповідь 502,
сервіс недоступний 503, таймаут 504.

Запуск із папки pr7:  uvicorn app.main:app --reload  ->  http://127.0.0.1:8000
"""

import logging
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import extraction, images, llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Розбір рахунків — ПР7")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


def result_to_dict(result: extraction.Result) -> dict:
    return {
        "decision": result.decision,
        "reasons": result.reasons,
        "document": result.document,
        "issues": [asdict(issue) for issue in result.issues],
        "image": result.image,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
        "raw": result.raw,
    }


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    # єдине поле запиту - файл; сторінка показує detail як текст
    return JSONResponse(status_code=400, content={"detail": "Додайте файл зображення в поле image."})


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/samples")
def api_samples() -> dict:
    groups = {}
    for folder in sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir()):
        files = sorted(f.name for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if files:
            groups[folder.name] = files
    return groups


@app.post("/api/extract")
async def api_extract(image: UploadFile = File(...)) -> dict:
    # читаю на байт більше за межу: якщо прочиталось більше - файл завеликий,
    # а весь гігабайт у память не тягну
    content = await image.read(images.UPLOAD_MAX_BYTES + 1)
    try:
        result = extraction.process(content)
    except images.ImageError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    except llm.LLMError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    return result_to_dict(result)
