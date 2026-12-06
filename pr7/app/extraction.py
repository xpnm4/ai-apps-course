"""Конвеєр: підготувати зображення -> вилучити поля -> перевірити -> вирішити.

Єдине місце, що знає всі кроки. Рішення ухвалює код, а не модель:
* reject - це не рахунок (правило document_type) або з документа
  нічого не взяти (ні позицій, ні коду/IBAN/суми постачальника);
* review - будь-яка помилка правил, критичне поле в unreadable, або
  знімок розмитіший за IMAGE_BLUR_REVIEW (якщо задано);
* auto - решта; попередження показуються, але людину не кличуть.
"""

import logging
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import images, llm, normalize, rules
from .rules import Issue

load_dotenv()
log = logging.getLogger("extraction")

CRITICAL = ["supplier.iban", "supplier.code", "total", "buyer.code", "number", "date"]
_blur = os.getenv("IMAGE_BLUR_REVIEW", "").strip()
BLUR_REVIEW = float(_blur) if _blur else None


@dataclass
class Result:
    """Те, з чим працює веб-рівень. document - поля після схеми, вже
    нормалізовані; raw - сира відповідь моделі (для розбору помилок)."""

    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    raw: str | None = None


def decide(document: dict | None, issues: list[Issue], sharpness: float | None = None) -> tuple[str, list[str]]:
    if document is None:
        return "reject", ["Модель не повернула даних документа."]

    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]

    not_invoice = [i for i in errors if i.rule == "document_type"]
    if not_invoice:
        return "reject", [i.message for i in not_invoice]

    has_anything = (document.get("items")
                    or any(not rules._empty(rules.get(document, p)) for p in ("supplier.code", "supplier.iban", "total")))
    if not has_anything:
        return "reject", ["З документа нічого не вдалося взяти: немає ні позицій, ні реквізитів, ні суми."]

    reasons = [f"{i.field}: {i.message}" for i in errors]
    unreadable = set(document.get("unreadable") or [])
    for path in CRITICAL:
        if path in unreadable and not any(i.field == path for i in errors):
            reasons.append(f"{path}: модель позначила поле як нечитабельне.")
    if BLUR_REVIEW is not None and sharpness is not None and sharpness < BLUR_REVIEW:
        reasons.append(f"Знімок розмитий (різкість {sharpness:g} < {BLUR_REVIEW:g}) — перевірте цифри або перезніміть.")

    if reasons:
        return "review", reasons + [f"{i.field}: {i.message}" for i in warnings]
    return "auto", ["Усі критичні поля на місці й пройшли перевірки."] + [f"{i.field}: {i.message}" for i in warnings]


def _mask(iban) -> str:
    s = normalize.iban(iban)
    return f"{s[:4]}…{s[-4:]}" if len(s) > 8 else "—"


def process(content: bytes) -> Result:
    t0 = time.perf_counter()
    prepared = images.prepare(content)
    t1 = time.perf_counter()
    extracted = llm.extract(prepared)
    t2 = time.perf_counter()
    issues = rules.check(extracted["data"])
    document = rules.normalized(extracted["data"])
    decision, reasons = decide(document, issues, prepared.sharpness)
    t3 = time.perf_counter()

    log.info("рішення %s; правила %s; IBAN %s", decision,
             sorted({i.rule for i in issues}) or "—", _mask(rules.get(document, "supplier.iban")))
    return Result(
        decision=decision,
        reasons=reasons,
        document=document,
        issues=issues,
        image={"original": prepared.original, "sent": prepared.sent, "sharpness": prepared.sharpness},
        model=extracted["model"],
        elapsed={"prepare": round(t1 - t0, 3), "extraction": round(t2 - t1, 2), "checks": round(t3 - t2, 4)},
        usage=extracted["usage"],
        raw=extracted["raw"],
    )
