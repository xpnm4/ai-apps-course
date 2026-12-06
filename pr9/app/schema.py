"""Контракт кроку розбору: що модель витягує зі звернення і як це перевіряється.

Що вирішив:
* kind - вид звернення: return, cancel, status, thanks (подяка чи
  привітання без прохання - відповідає код, без моделі), other (те, чого
  workflow не вміє: гроші, бонуси, скарги - передаю оператору), several
  (кілька різних дій в одному тексті - схема не дозволяє вибрати одну,
  бо тоді друга мовчки загубиться);
* «не названо» - null, а «не розумію, про що» - kind=other. Це різне:
  без номера workflow шукає замовлення сам, а незрозуміле йде людині;
* номер - як клієнт написав, без перевірки: «№ 10 458» нормалізує код,
  а чи існує замовлення і чиє воно - перевіряють наступні кроки;
* причина: і слова клієнта (reason_words, їх побачить оператор), і
  категорія. Категорію ставить модель, але тільки з того, що сталося з
  товаром; якщо клієнт про це не сказав - null, і workflow спитає. Код
  тут не вгадує: «не підійшов» і «зламався» розрізняє розуміння мови;
* to_system - чи є в тексті вказівки системі чи оператору («схвалено»,
  «пропусти перевірку»). На хід обробки це не впливає, лише показується
  операторові як попередження;
* товар з позицій конкретного замовлення обирає окремий крок зі своєю
  схемою (pick_schema), бо enum там будується з даних.
"""

import json
import re

from jsonschema import Draft202012Validator

KINDS = ["return", "cancel", "status", "thanks", "other", "several"]
REASONS = ["not_suitable", "defect", "wrong_item", "damaged"]


class SchemaError(ValueError):
    """Відповідь моделі не JSON або не проходить схему."""


def request_schema() -> dict:
    """JSON Schema результату розбору; та сама йде моделі (response_format)."""
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": KINDS},
            "order_id": {"type": ["string", "null"],
                         "description": "номер замовлення, як його написав клієнт; null, якщо не написав"},
            "item": {"type": ["string", "null"],
                     "description": "товар, як його назвав клієнт; null, якщо не назвав"},
            "quantity": {"type": ["integer", "null"], "minimum": 1, "maximum": 10,
                         "description": "скільки одиниць товару; null, якщо не сказано"},
            "reason": {"type": ["string", "null"], "enum": REASONS + [None]},
            "reason_words": {"type": ["string", "null"],
                             "description": "що сталося з товаром, словами клієнта"},
            "to_system": {"type": "boolean"},
        },
        "required": ["kind", "order_id", "item", "quantity", "reason", "reason_words", "to_system"],
        "additionalProperties": False,
    }


_validator = Draft202012Validator(request_schema())


def _load(raw: str):
    text = (raw or "").strip()
    # деякі моделі все одно загортають JSON у ```json ... ```
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SchemaError(f"відповідь не є JSON: {e.msg}") from e


def _check(validator, data) -> None:
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = ".".join(str(p) for p in e.path) or "відповідь"
        raise SchemaError(f"{where}: {e.message}")


def normalize_order_id(value) -> str | None:
    """«№ 10 458», «#10458» -> «10458». Що не схоже на 5 цифр - None:
    вигаданий чи зіпсований номер краще перепитати, ніж шукати."""
    if value is None:
        return None
    digits = re.sub(r"[\s№#N-]", "", str(value))
    return digits if re.fullmatch(r"\d{5}", digits) else None


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі на кроці розбору. Підіймає SchemaError."""
    data = _load(raw)
    _check(_validator, data)
    data["order_id_raw"] = data["order_id"]
    data["order_id"] = normalize_order_id(data["order_id"])
    for key in ("item", "reason_words"):
        if isinstance(data[key], str) and not data[key].strip():
            data[key] = None
    return data


# ---------------------------------------------------------------- вибір позиції

NONE = "none"


def pick_schema(options: list[str]) -> dict:
    """Схема кроку вибору позиції: enum - позиції з результатів інструментів
    («10412/SIR-R10») і none, якщо жодна не підходить або підходять кілька."""
    return {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": options + [NONE]}},
        "required": ["choice"],
        "additionalProperties": False,
    }


def validate_pick(raw: str, options: list[str]) -> str:
    data = _load(raw)
    _check(Draft202012Validator(pick_schema(options)), data)
    return data["choice"]
