# ПР2. Локальний inference спеціалізованої моделі

Веб-застосунок: завантажуєш зображення - показує знайдені обʼєкти (клас, рамка, впевненість), їх кількість і час inference.
Модель - YOLOv8n (pretrained, COCO), працює локально, без зовнішнього API.

## Запуск

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python check_env.py
uvicorn app.main:app --reload
```

Відкрити http://127.0.0.1:8000

## Структура

- `app/detector.py` - робота з моделлю: завантаження (один раз), inference, фільтр за порогом, час, перевірка файлу
- `app/main.py` - FastAPI: сторінка і ендпоінт `POST /api/detect?confidence=0.25`
- `app/templates/index.html` - сторінка: вибір файлу, повзунок порога, рамки на картинці і таблиця
- `eval/` - зображення для оцінювання, `expected.json`, скрипт `run_eval.py` і результати `results.md`

## Відповідь `/api/detect`

```json
{
  "count": 2,
  "objects": [
    {"class": "person", "confidence": 0.84, "box": {"x1": 120, "y1": 40, "x2": 560, "y2": 710}}
  ],
  "confidence_threshold": 0.25,
  "inference_ms": 85.3,
  "image_size": {"width": 1280, "height": 720}
}
```

Координати рамки - в пікселях оригінального зображення (лівий верхній і правий нижній кут).

| Код | Коли |
|---|---|
| 200 | все добре |
| 400 | порожній файл |
| 413 | файл більший за 10 МБ |
| 415 | файл не є зображенням |
| 422 | немає файлу або поріг не від 0 до 1 |
| 500 | помилка моделі |
