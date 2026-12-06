"""Схема відповіді помічника і її перевірка.

Модель повертає тільки те, що може знати з розмови і правил.
Чи передавати розмову оператору, вирішує код (app/llm.py), а не модель.
"""

import json
import re

from jsonschema import Draft202012Validator

TOPICS = ["замовлення", "доставка", "оплата", "повернення", "гарантія", "інше"]

SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {
            "type": "string",
            "description": "Текст відповіді для клієнта українською, без markdown",
            "minLength": 1,
            "maxLength": 1500,
        },
        "topic": {
            "type": "string",
            "enum": TOPICS,
            "description": "Тема звернення з фіксованого переліку",
        },
        "grounded": {
            "type": "boolean",
            "description": "true - відповідь узята з правил магазину; false - правила про це мовчать",
        },
        "needs_clarification": {
            "type": "boolean",
            "description": "true - у reply поставлено уточнююче питання клієнту",
        },
        "order_number": {
            "type": ["string", "null"],
            "pattern": "^[0-9]{6}$",
            "description": "Номер замовлення (6 цифр), якщо клієнт його називав у розмові, інакше null",
        },
    },
    "required": ["reply", "topic", "grounded", "needs_clarification", "order_number"],
    "additionalProperties": False,
}

_validator = Draft202012Validator(SCHEMA)


class SchemaError(Exception):
    """Відповідь моделі не пройшла перевірку. Текст - що саме не так."""


def output_schema():
    return SCHEMA


def _strip_fences(raw):
    # модель іноді загортає JSON у ```json ... ```
    raw = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.S)
    return m.group(1) if m else raw


def validate(raw):
    try:
        data = json.loads(_strip_fences(raw or ""))
    except json.JSONDecodeError as e:
        raise SchemaError(f"відповідь не є JSON ({e.msg})")

    errors = sorted(_validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        msgs = []
        for e in errors[:5]:
            where = ".".join(str(p) for p in e.path) or "(корінь)"
            msgs.append(f"{where}: {e.message}")
        raise SchemaError("; ".join(msgs))

    if not data["reply"].strip():
        raise SchemaError("reply: порожній текст")
    return data


def check_order_number(data, conversation_text):
    """Семантична перевірка: номер замовлення має реально бути в розмові.

    Схема бачить лише формат (6 цифр), а вигаданий номер теж має 6 цифр.
    Повертає True, якщо номер довелося прибрати.
    """
    number = data.get("order_number")
    if number and number not in conversation_text:
        data["order_number"] = None
        return True
    return False
