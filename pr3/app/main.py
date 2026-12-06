import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

app = FastAPI(title="Помічник служби підтримки - ПР3")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
# файл з правилами можна підмінити через .env, за замовчуванням context.md
CONTEXT_FILE = Path(os.getenv("CONTEXT_FILE", Path(__file__).parent.parent / "context.md"))


class Question(BaseModel):
    question: str = ""


def load_context():
    # читаю кожен раз, щоб зміна файлу діяла без перезапуску
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/ask")
def api_ask(payload: Question):
    try:
        return llm.ask(payload.question, load_context())
    except llm.LLMError as e:
        return JSONResponse(status_code=e.status, content={"detail": e.message})
    except OSError:
        logging.exception("не вдалося прочитати %s", CONTEXT_FILE)
        return JSONResponse(status_code=500, content={"detail": "Не вдалося завантажити правила магазину."})
