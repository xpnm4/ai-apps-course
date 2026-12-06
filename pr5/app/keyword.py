"""Пошук за ключовими словами — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Без цього модуля не буде з чим
порівнювати семантичний пошук, а без порівняння — не буде відповіді на
питання, чи він узагалі потрібен для цієї колекції.

BM25 (rank_bm25). Розбиття на слова однакове для фрагментів і запиту,
оцінка BM25 у своїх одиницях - з косинусом її напряму не порівняти.
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit


# зводити слова до основи (грубо, відрізанням закінчень). За порівнянням стемінг робив гірше, тому за замовчуванням вимкнений.
STEMMING = os.getenv("KEYWORD_STEMMING", "0") == "1"

# закінчення українських слів, від довших до коротших
_ENDINGS = sorted("""
ами ями ові еві ого ому ему ими іми ій ий ої ою ею ях ах ам ям ом ем ів їв
ити ати ути ння ться ся ть ти ла ло ли но то
а я о е у ю і ї и й ь
""".split(), key=len, reverse=True)

_WORD = re.compile(r"[\w]+(?:[-'ʼ’][\w]+)*", re.UNICODE)


def stem(word):
    if not STEMMING or len(word) <= 4 or any(ch.isdigit() for ch in word):
        return word
    for end in _ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 4:
            return word[: -len(end)]
    return word


@dataclass
class KeywordIndex:
    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Нижній регістр, апострофи до одного вигляду, слова з дефісом (артикули
    OR-X2-BLK) лишаються цілим токеном і ще розбиваються на частини."""
    text = text.lower().replace("’", "ʼ").replace("'", "ʼ")
    tokens = []
    for word in _WORD.findall(text):
        if "-" in word:
            tokens.append(word)
            tokens.extend(stem(p) for p in word.split("-") if p)
        else:
            tokens.append(stem(word))
    return tokens


def build(chunks: list[Chunk]) -> KeywordIndex:
    corpus = [tokenize(c.text) for c in chunks]
    return KeywordIndex(chunks=chunks, extra={"bm25": BM25Okapi(corpus)})


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    # фільтри ті самі і так само до ранжування
    from .index import filter_mask, limit_per_doc

    mask = filter_mask(index.chunks, filters)
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = np.asarray(index.extra["bm25"].get_scores(tokens), dtype=float)
    # нульова оцінка = жодного спільного слова, такі не показую
    order = [i for i in np.argsort(-scores) if mask[i] and scores[i] > 0]
    taken = limit_per_doc(order, index.chunks, top_k)
    return [Hit(chunk=index.chunks[i], score=round(float(scores[i]), 3)) for i in taken]
