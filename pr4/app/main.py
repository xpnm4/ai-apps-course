import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

app = FastAPI(title="Помічник служби підтримки - ПР4")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(os.getenv("CONTEXT_FILE", Path(__file__).parent.parent / "context.md"))


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = ""
    # історію веде сторінка; в llm.py вона чиститься (тільки user/assistant, обрізка)
    history: list[Turn] = []


def load_context():
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    history = [turn.model_dump() for turn in payload.history]
    try:
        return llm.ask(payload.message, history, load_context())
    except llm.LLMError as e:
        return JSONResponse(status_code=e.status, content={"detail": e.message})
    except OSError:
        logging.exception("не вдалося прочитати %s", CONTEXT_FILE)
        return JSONResponse(status_code=500, content={"detail": "Не вдалося завантажити правила магазину."})
