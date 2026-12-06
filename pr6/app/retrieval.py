"""Відбір фрагментів для моделі та збирання контексту.

Пошук не переписую - беру свій з ПР5 (index.search, keyword.search).
Що вирішується тут:
* обовʼязкові фільтри коду: audience = клієнти і status = чинний
  (RAG_AUDIENCE, RAG_STATUS). Користувач їх не задає і не знімає.
  Архів моделі не показую зовсім: суперечність у контексті (1500 і
  2000 грн) гірша, ніж відсутність старої редакції. Клієнт із
  замовленням 2025 року отримає чинні правила, а про старі - до оператора;
* користувач може фільтрувати тільки product і category;
* шукаю ширше (SEARCH_TOP_K=8), моделі віддаю RAG_CONTEXT_CHUNKS (4);
  поріг SIMILARITY_THRESHOLD з ПР5 (0.82) - нижче нього не віддаю нічого,
  і тоді модель не викликається;
* RAG_SEARCH=hybrid - злиття семантики і BM25 за позиціями (RRF),
  BM25 додається, тільки якщо семантика дала щось вище порога;
* у контексті найкраще першим (RAG_ORDER=best_first) або останнім.
"""

import logging
import math
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from . import index as vindex
from . import keyword
from .documents import Chunk
from .index import FilterError, Hit, SearchIndex
from .keyword import KeywordIndex

load_dotenv()
log = logging.getLogger("retrieval")

CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
CHARS_PER_TOKEN = float(os.getenv("LLM_CHARS_PER_TOKEN", "5"))
SEARCH_MODE = os.getenv("RAG_SEARCH", "semantic").strip()
ORDER = os.getenv("RAG_ORDER", "best_first").strip()
AUDIENCE = os.getenv("RAG_AUDIENCE", "клієнти").strip()
STATUS = os.getenv("RAG_STATUS", "чинний").strip()

USER_FILTERS = ("product", "category")
SERVER_FILTERS = ("audience", "status")
RRF_K = 60


@dataclass
class Source:
    """Фрагмент у контексті: ref - номер, на який посилається модель."""

    ref: int
    chunk: Chunk
    score: float


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def effective_filters(filters: dict | None) -> dict:
    """Фільтри користувача + обовʼязкові фільтри коду."""
    result = {}
    for key, value in (filters or {}).items():
        if key in SERVER_FILTERS:
            raise FilterError(f"фільтр «{key}» задає сервер, змінити його не можна")
        if key not in USER_FILTERS:
            raise FilterError(f"невідоме поле фільтра «{key}»; можна: {', '.join(USER_FILTERS)}")
        if value is None or str(value).strip() == "":
            continue
        result[key] = str(value).strip()
    if AUDIENCE:
        result["audience"] = AUDIENCE
    if STATUS:
        result["status"] = STATUS
    return result


def _hybrid(semantic: list[Hit], kw: list[Hit]) -> list[Hit]:
    """Reciprocal Rank Fusion: оцінки в різних одиницях, тому зливаю за позиціями.
    У Hit лишаю косинус, якщо він є (його видно на сторінці), інакше 0."""
    fused, by_key = {}, {}
    for hits in (semantic, kw):
        for rank, h in enumerate(hits, start=1):
            key = (h.chunk.source, h.chunk.metadata.get("chunk"))
            fused[key] = fused.get(key, 0.0) + 1 / (RRF_K + rank)
            by_key.setdefault(key, h)
    sem_scores = {(h.chunk.source, h.chunk.metadata.get("chunk")): h.score for h in semantic}
    order = sorted(fused, key=lambda k: -fused[k])
    return [Hit(chunk=by_key[k].chunk, score=sem_scores.get(k, 0.0)) for k in order]


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> list[Hit]:
    """Влучення для моделі, за спаданням релевантності. Порожньо - "у базі немає"."""
    from . import embeddings  # модель вантажиться тільки коли справді треба

    active = effective_filters(filters)
    vector = embeddings.embed_query(query)
    hits = vindex.search(index, vector, top_k=vindex.DEFAULT_TOP_K, filters=active,
                         threshold=vindex.SIMILARITY_THRESHOLD)
    if hits and SEARCH_MODE == "hybrid" and keyword_index is not None:
        kw = keyword.search(keyword_index, query, top_k=vindex.DEFAULT_TOP_K, filters=active)
        hits = _hybrid(hits, kw)
    return hits[:CONTEXT_CHUNKS]


def label(ref: int, chunk: Chunk) -> str:
    m = chunk.metadata
    text = f"[{ref}] {m.get('title') or chunk.source}"
    if m.get("heading"):
        text += f" > {m['heading']}"
    if m.get("updated"):
        text += f" (редакція {m['updated']})"
    return text


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> tuple[str, list[Source]]:
    """Текст контексту з позначками [n] і джерела в тому ж порядку.

    Фрагменти беру за спаданням оцінки; той, що не вміщується в бюджет,
    пропускаю (і пишу в лог). Номери - підряд у порядку в контексті.
    """
    kept, used = [], 0
    for hit in hits:
        cost = estimate_tokens(label(0, hit.chunk) + "\n" + hit.chunk.text)
        if used + cost > budget:
            log.info("не вмістився в бюджет %s: %s > %s", budget, hit.chunk.source, hit.chunk.metadata.get("heading"))
            continue
        kept.append(hit)
        used += cost
    if ORDER == "best_last":
        kept = list(reversed(kept))

    blocks, sources = [], []
    for ref, hit in enumerate(kept, start=1):
        blocks.append(f"{label(ref, hit.chunk)}\n{hit.chunk.text}")
        sources.append(Source(ref=ref, chunk=hit.chunk, score=hit.score))
    return "\n\n".join(blocks), sources
