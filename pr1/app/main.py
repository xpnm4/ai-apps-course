# Запуск: uvicorn app.main:app --reload
# Потім відкрити http://127.0.0.1:8000

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from . import weather

app = FastAPI(title="Погода — ПР1")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/weather")
def api_weather(city: str = ""):
    try:
        return weather.get_current_weather(city)
    except weather.WeatherError as e:
        return JSONResponse(status_code=e.status, content={"error": e.message})
