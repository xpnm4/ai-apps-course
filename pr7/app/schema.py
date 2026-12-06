"""Контракт відповіді моделі і його перевірка.

Поля - як у samples/expected.json. Усі значення - рядки, як надруковано,
або null: суми не числами, щоб не губити копійки у float, і щоб модель
нічого не "нормалізувала" сама - це робить код (app/normalize.py).
null - значення немає в документі або не читається; щоб розрізнити ці
два випадки, модель додає шлях нечитабельного поля в `unreadable`.
Схема перевіряє лише форму; зміст перевіряє app/rules.py.
"""

import json
import re

from jsonschema import Draft202012Validator

_STR = {"type": ["string", "null"]}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


SCHEMA = _obj({
    "document_type": {**_STR, "description": "Назва документа із заголовка, як надруковано"},
    "number": {**_STR, "description": "Номер документа"},
    "date": {**_STR, "description": "Дата документа, як надруковано"},
    "valid_until": {**_STR, "description": "Строк дії / сплатити до; null, якщо в документі немає"},
    "supplier": _obj({
        "name": {**_STR, "description": "Постачальник - хто виставив документ"},
        "code": {**_STR, "description": "ЄДРПОУ або РНОКПП постачальника"},
        "iban": {**_STR, "description": "IBAN постачальника"},
    }),
    "buyer": _obj({
        "name": {**_STR, "description": "Покупець / платник"},
        "code": {**_STR, "description": "ЄДРПОУ або РНОКПП покупця"},
    }),
    "items": {
        "type": "array",
        "items": _obj({
            "name": _STR, "unit": _STR, "quantity": _STR, "price": _STR, "amount": _STR,
        }),
    },
    "total_without_vat": {**_STR, "description": "Разом без ПДВ"},
    "vat": {**_STR, "description": "Сума ПДВ; для неплатника ПДВ - як надруковано"},
    "total": {**_STR, "description": "Усього до сплати"},
    "unreadable": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Шляхи полів, які є на знімку, але не читаються, напр. supplier.iban, items.2.amount",
    },
})

_validator = Draft202012Validator(SCHEMA)


class SchemaError(Exception):
    """Відповідь не пройшла перевірку. Текст - що саме не так."""


def output_schema() -> dict:
    return SCHEMA


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.S)
    return m.group(1) if m else raw


def validate(raw: str) -> dict:
    try:
        data = json.loads(_strip_fences(raw or ""))
    except json.JSONDecodeError as e:
        raise SchemaError(f"відповідь не є JSON ({e.msg}, позиція {e.pos})") from e
    errors = sorted(_validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "корінь"
        raise SchemaError(f"{where}: {e.message}")
    return data
