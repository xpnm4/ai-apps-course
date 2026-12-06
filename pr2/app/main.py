from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from . import detector

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app):
    # модель вантажиться один раз при старті сервера
    detector.load_model()
    yield


app = FastAPI(title="Детекція обʼєктів - ПР2", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/detect")
def api_detect(
    image: UploadFile = File(...),
    confidence: float = Query(detector.DEFAULT_CONFIDENCE, ge=0, le=1),
):
    # звичайний def, щоб FastAPI запускав модель в окремому потоці
    # і сервер не "зависав" на час inference
    content = image.file.read()
    try:
        return detector.detect(content, confidence)
    except detector.DetectionError as e:
        return JSONResponse(status_code=e.status, content={"error": e.message})
