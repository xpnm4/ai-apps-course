"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Модель: intfloat/multilingual-e5-small - багатомовна (є українська),
384 виміри, вхід до 512 токенів, нормально працює на CPU.
"""

import os

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі ембедінгів. Для локальної моделі — ідентифікатор на
# Hugging Face Hub; для моделі через API — назва в провайдера.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


# Моделі e5 навчені з префіксами "query: " для запиту і "passage: " для тексту
# (так написано в картці моделі). Для інших моделей префікси вимикаються.
USE_PREFIXES = os.getenv("EMBEDDING_PREFIXES", "1") == "1" and "e5" in MODEL_NAME.lower()
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH", "32"))

_model = None


def get_model():
    # модель вантажиться один раз (кілька секунд і ~500 МБ памʼяті)
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _encode(texts):
    # normalize_embeddings=True - вектори одиничної довжини, тоді косинус = скалярний добуток
    vectors = get_model().encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def embed_passages(texts: list[str]) -> np.ndarray:
    if USE_PREFIXES:
        texts = ["passage: " + t for t in texts]
    return _encode(texts)


def embed_query(text: str) -> np.ndarray:
    if USE_PREFIXES:
        text = "query: " + text
    return _encode([text])[0]
