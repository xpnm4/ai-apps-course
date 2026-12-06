"""Схема відповіді моделі і її перевірка (за основу взято ПР4).

Модель повертає три речі: текст для клієнта, номери фрагментів, на які
спирається, і ознаку "відповідь знайдено". Схема перевіряє лише форму;
чи існують названі номери серед показаних і чи можна вірити `found` -
перевіряє app/rag.py.
"""

import json
import re

from jsonschema import Draft202012Validator

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "Відповідь клієнту українською, простим текстом, з посиланнями [n] на фрагменти",
            "minLength": 1,
            "maxLength": 1500,
        },
        "refs": {
            "type": "array",
            "description": "Номери фрагментів контексту, на яких ґрунтується відповідь",
            "items": {"type": "integer", "minimum": 1},
            "uniqueItems": True,
        },
        "found": {
            "type": "boolean",
            "description": "true - відповідь є у фрагментах; false - у фрагментах її немає",
        },
    },
    "required": ["answer", "refs", "found"],
    "additionalProperties": False,
}

_validator = Draft202012Validator(SCHEMA)


class SchemaError(Exception):
    """Відповідь моделі не пройшла перевірку. Текст - що саме не так."""


def output_schema() -> dict:
    return SCHEMA


def _strip_fences(raw: str) -> str:
    # модель іноді загортає JSON у ```json ... ```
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
