"""Робота з моделлю YOLO (детекція обʼєктів).

Тільки цей файл знає про ultralytics. main.py отримує звідси
готовий словник з результатом.
"""

import io
import time

from PIL import Image
from ultralytics import YOLO

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 МБ

_model = None


class DetectionError(Exception):
    """Помилка, яку можна показати користувачу. status - HTTP-код."""

    def __init__(self, message, status=500):
        super().__init__(message)
        self.message = message
        self.status = status


class BadImageError(DetectionError):
    """Проблема з файлом від користувача (порожній, не картинка, завеликий)."""

    def __init__(self, message, status=400):
        super().__init__(message, status)


def load_model():
    # модель вантажимо тільки один раз, далі віддаємо ту саму
    global _model
    if _model is None:
        print(f"Завантаження моделі {WEIGHTS}...")
        _model = YOLO(WEIGHTS)
    return _model


def _open_image(image_bytes):
    if not image_bytes:
        raise BadImageError("Файл порожній")
    if len(image_bytes) > MAX_FILE_SIZE:
        raise BadImageError("Файл завеликий (максимум 10 МБ)", status=413)
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception:
        raise BadImageError("Це не зображення або файл пошкоджений", status=415)
    return img.convert("RGB")


def detect(image_bytes, confidence=DEFAULT_CONFIDENCE):
    if not 0 <= confidence <= 1:
        raise BadImageError("Поріг має бути від 0 до 1", status=422)

    img = _open_image(image_bytes)
    model = load_model()

    # час рахую тільки для самого inference, без читання файлу
    start = time.perf_counter()
    try:
        results = model.predict(img, conf=confidence, verbose=False)
    except Exception as e:
        print("Помилка моделі:", e)
        raise DetectionError("Не вдалося обробити зображення моделлю")
    inference_ms = (time.perf_counter() - start) * 1000

    result = results[0]
    objects = []
    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < confidence:  # на всяк випадок ще раз фільтруємо
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        objects.append({
            "class": result.names[int(box.cls[0])],
            "confidence": round(conf, 3),
            "box": {
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2),
            },
        })

    objects.sort(key=lambda o: o["confidence"], reverse=True)

    return {
        "count": len(objects),
        "objects": objects,
        "confidence_threshold": confidence,
        "inference_ms": round(inference_ms, 1),
        "image_size": {"width": img.width, "height": img.height},
    }
