"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його: перераховувати ембедінги колекції на кожен запуск — марна
трата часу, а на кожен запит — тим паче.

Веб-рівень (`app/main.py`) звертається сюди з вектором запиту й отримує
список влучень із оцінкою схожості. Звідки береться вектор — не справа
індексу; що показувати клієнтові — не його справа теж.

Схожість - косинус (вектори нормалізовані), пошук - повний перебір numpy.
Фільтри за метаданими застосовуються до ранжування.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None
# скільки фрагментів одного документа максимум у видачі (щоб top-5 не був 5 шматками одного файлу)
MAX_PER_DOC = int(os.getenv("SEARCH_MAX_PER_DOC", "2"))
# поля, за якими можна фільтрувати
FILTER_FIELDS = ("category", "product", "audience", "status", "source")


class IndexNotReady(Exception):
    """Індекс не збудовано або він не підходить до поточної моделі."""


class FilterError(Exception):
    """Фільтр за полем, якого немає."""


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори:
    без неї індекс, збудований однією моделлю, мовчки шукатиме векторами
    іншої.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str, extra: dict | None = None) -> SearchIndex:
    if len(chunks) != len(vectors):
        raise ValueError(f"фрагментів {len(chunks)}, а векторів {len(vectors)}")
    vectors = np.asarray(vectors, dtype=np.float32)
    # нормалізую ще раз на всяк випадок: схожість - косинус, тобто скалярний добуток одиничних векторів
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-12, None)
    return SearchIndex(chunks=chunks, vectors=vectors, model_name=model_name, extra=extra or {})


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    chunks = [{"text": c.text, "source": c.source, "metadata": c.metadata} for c in index.chunks]
    (path / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    # поруч з векторами - звідки вони: модель, префікси, параметри поділу, розмірність
    meta = {"model_name": index.model_name, "count": len(index), "dim": int(index.vectors.shape[1]), **index.extra}
    (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    if not (path / "meta.json").exists() or not (path / "vectors.npy").exists():
        raise IndexNotReady("індекс не збудовано - виконайте python ingest.py у папці pr5")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    vectors = np.load(path / "vectors.npy")
    raw = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk(text=c["text"], source=c["source"], metadata=c["metadata"]) for c in raw]
    if len(chunks) != len(vectors):
        raise IndexNotReady("індекс пошкоджено: кількість векторів і фрагментів не збігається - перебудуйте")
    extra = {k: v for k, v in meta.items() if k not in ("model_name", "count", "dim")}
    return SearchIndex(chunks=chunks, vectors=vectors, model_name=meta["model_name"], extra=extra)


def filter_mask(chunks: list[Chunk], filters: dict | None) -> np.ndarray:
    """Маска дозволених фрагментів. Фільтр застосовується ДО ранжування:
    top-k рахується серед дозволених, тому після фільтра не лишається порожньо."""
    mask = np.ones(len(chunks), dtype=bool)
    for key, value in (filters or {}).items():
        if key not in FILTER_FIELDS:
            raise FilterError(f"невідоме поле фільтра: {key}. Можна: {', '.join(FILTER_FIELDS)}")
        if value in (None, ""):
            continue
        want = str(value).strip().lower()
        for i, c in enumerate(chunks):
            have = c.source if key == "source" else str(c.metadata.get(key, ""))
            if have.strip().lower() != want:
                mask[i] = False
    return mask


def limit_per_doc(order, chunks, top_k, max_per_doc=MAX_PER_DOC):
    """Пройти по відсортованих індексах і взяти top_k, не більше max_per_doc з одного файлу."""
    taken, per_doc = [], {}
    for i in order:
        src = chunks[i].source
        if max_per_doc and per_doc.get(src, 0) >= max_per_doc:
            continue
        per_doc[src] = per_doc.get(src, 0) + 1
        taken.append(i)
        if len(taken) == top_k:
            break
    return taken


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    mask = filter_mask(index.chunks, filters)
    q = np.asarray(query_vector, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    # повний перебір: одне множення матриці на вектор, для сотень фрагментів - мілісекунди
    scores = index.vectors @ q
    scores[~mask] = -np.inf
    order = [i for i in np.argsort(-scores) if mask[i]]
    if threshold is not None:
        order = [i for i in order if scores[i] >= threshold]
    taken = limit_per_doc(order, index.chunks, top_k)
    return [Hit(chunk=index.chunks[i], score=round(float(scores[i]), 4)) for i in taken]
