# ПР1. Інтеграція зовнішнього REST API

Веб-застосунок, який за назвою міста показує поточну температуру і швидкість вітру (Open-Meteo).

## Запуск

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Відкрити http://127.0.0.1:8000

## Структура

- `app/weather.py` — запити до Open-Meteo (геокодування + прогноз), timeout, обробка помилок
- `app/main.py` — FastAPI: сторінка і ендпоінт `/api/weather?city=...`
- `app/templates/index.html` — сторінка з формою
- `samples/` — приклади відповідей API

## Коди відповіді `/api/weather`

| Код | Коли |
|---|---|
| 200 | погода знайдена |
| 400 | порожня назва міста |
| 404 | місто не знайдено |
| 502 | API повернуло помилку 4xx або некоректну відповідь |
| 503 | немає з'єднання або помилка 5xx на сервері API |
| 504 | API не відповіло вчасно (timeout) |
