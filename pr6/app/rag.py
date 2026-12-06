"""Конвеєр: питання -> пошук -> контекст -> модель -> перевірки кодом -> Answer.

Тільки цей модуль знає всі кроки. Що перевіряю сам, не довіряючи моделі:
* нічого вище порога - модель не викликаю, відповідь "у базі немає";
* JSON не пройшов схему і після повтору - безпечна відповідь;
* номери посилань: беру з refs і з [n] у тексті, неіснуючі викидаю;
* found=true без жодного справжнього посилання - не вірю, безпечна відповідь;
* числа у відповіді, яких немає ні в процитованих фрагментах, ні в
  питанні, - позначка "перевірте у джерелі".
Як джерела клієнт бачить тільки процитовані фрагменти; усе, що бачила
модель, іде в `retrieved` (для налагодження).
"""

import logging
import re
import time
from dataclasses import dataclass, field

from . import llm, retrieval
from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source

log = logging.getLogger("rag")

NOT_FOUND = "У базі знань немає інформації про це. Зверніться, будь ласка, до служби підтримки."
SAFE_TEXT = "Не вдалося сформувати відповідь, звернення передано оператору."
CHECK_NOTE = "Перевірте, будь ласка, у джерелі: частину відповіді не вдалося звірити з документами."

_REF = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1], а модель іноді пише [1, 2]
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class Answer:
    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    checks: list[str] = field(default_factory=list)


def _ref_numbers(text: str) -> list[int]:
    return [int(n) for group in _REF.findall(text) for n in group.split(",")]


def _drop_refs(text: str, bad: list[int]) -> str:
    """Прибрати з тексту посилання на номери, яких моделі не показували."""
    def fix(m):
        keep = [n.strip() for n in m.group(1).split(",") if int(n) not in bad]
        return f"[{', '.join(keep)}]" if keep else ""
    return _REF.sub(fix, text)


def _numbers(text: str) -> set[str]:
    # "2 000" і "2000" - одне число: прибираю пробіли між групами цифр
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", text)
    return {n.replace(",", ".") for n in _NUM.findall(text)}


def answer(
    question: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> Answer:
    started = time.perf_counter()
    hits = retrieval.retrieve(question, index, keyword_index, filters)
    context, shown = retrieval.build_context(hits)
    t_retrieval = round(time.perf_counter() - started, 3)
    retrieved = [Hit(chunk=s.chunk, score=s.score) for s in shown]

    if not shown:
        checks = ["модель не викликалась: нічого вище порога"]
        log.info("перевірки: %s", checks)
        return Answer(text=NOT_FOUND, found=False, retrieved=[], model=None,
                      elapsed={"retrieval": t_retrieval}, checks=checks)

    result = llm.ask(question, context)
    elapsed = {"retrieval": t_retrieval, "generation": result["elapsed"]}
    base = dict(retrieved=retrieved, model=result["model"], elapsed=elapsed, usage=result["usage"])

    if not result["valid"]:
        checks = [f"відповідь не пройшла схему: {result['error']}"]
        log.warning("перевірки: %s", checks)
        return Answer(text=SAFE_TEXT, found=False, checks=checks, **base)

    data = result["data"]
    text, found = data["answer"].strip(), data["found"]
    checks = []

    by_ref = {s.ref: s for s in shown}
    named = list(dict.fromkeys(list(data["refs"]) + _ref_numbers(text)))
    bad = [n for n in named if n not in by_ref]
    for n in bad:
        checks.append(f"хибне посилання [{n}]")
    if bad:
        text = _drop_refs(text, bad)
    refs = [n for n in named if n in by_ref]

    if not found:
        if refs:
            checks.append("модель сказала found=false, але послалася на джерела - джерела не показую")
        sources = []
    elif not refs:
        checks.append("found=true без жодного справжнього посилання - відповідь замінено")
        text, found, sources = SAFE_TEXT, False, []
    else:
        sources = [by_ref[n] for n in sorted(refs)]
        known = _numbers(question)
        for s in sources:
            known |= _numbers(s.chunk.text)
        unknown = sorted(_numbers(_REF.sub("", text)) - known)
        for n in unknown:
            checks.append(f"число {n} не знайдено в джерелах")
        if unknown:
            text = f"{CHECK_NOTE} {text}"

    if checks:
        log.warning("перевірки: %s", checks)
    return Answer(text=text, found=found, sources=sources, checks=checks, **base)
