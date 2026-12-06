"""Вартість виклику: токени → гроші.

Провайдер тарифікує токени окремо на вході й на виході; кешовані ним
вхідні токени — дешевше. Ціни — з `.env`, за мільйон токенів; значення
зі зразка орієнтовні, чинні — на сторінці цін провайдера. Безкоштовний
рівень не скасовує розрахунку: рахуємо так, ніби платимо, інакше нема
чого обмежувати й порівнювати.

Модуль знає лише ціни та `usage`; про провайдерів, чернетки й журнал
він не знає. Шлюз викликає `estimate` після кожного звертання і кладе
результат у `Result.cost` та в журнал; ліміт (`budget.py`) додає його
до витрат дня.

Функція нижче — заготовка. Рішення з розділу 2 практичної роботи:

* назви полів `usage`: OpenAI-сумісний API віддає `prompt_tokens`,
  `completion_tokens`, іноді `prompt_tokens_details.cached_tokens`;
  підставний провайдер — те, що ви в ньому напишете. Що робити з
  полями, яких немає;
* `usage` не прийшов (потік обірвано, провайдер не підтримує
  `stream_options`): повернути `None`, нуль чи оцінку за довжиною
  тексту (приблизно 4 символи на токен для англійської, для
  української помітно менше)? Якщо оцінку — вона має бути позначена
  як оцінка, а не факт, у `Result` і в журналі;
* чия ціна: модель запасного варіанту може коштувати інакше, ніж
  основна; підставний провайдер за замовчуванням рахується за цінами
  справжнього (`MOCK_BILLABLE=1`), щоб бюджет можна було перевірити
  без ключа — чи лишати так;
* одиниці й округлення: долари з шістьма знаками, центи, мікродолари?
  Суми за день складаються з тисяч дрібних чисел.
"""

import math
import os

from dotenv import load_dotenv

load_dotenv()

# Ціни за мільйон токенів, у доларах.
PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.30"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "2.50"))
_cached = os.getenv("LLM_PRICE_CACHED_INPUT_PER_1M", "")
PRICE_CACHED_INPUT = float(_cached) if _cached else PRICE_INPUT * 0.25
MOCK_BILLABLE = os.getenv("MOCK_BILLABLE", "1") == "1"

# Скільки символів на токен, коли рахувати доводиться за текстом. На
# справжніх відповідях gemini-3.1-flash-lite українською вийшло 2.6–2.7
# символу на токен на вході і 2.9–3.0 на виході (сценарій 17); для
# англійської було б близько 4. Беремо 2.5: оцінка має бути не нижчою
# за факт.
CHARS_PER_TOKEN = float(os.getenv("COST_CHARS_PER_TOKEN", "2.5"))

# Долари з вісьмома знаками: тисяча звертань по частці цента не
# губиться на округленні, а на сторінці показуємо 4–6 знаків.
DIGITS = 8


def settings() -> dict:
    """Чинні ціни — для сторінки й журналу."""
    return {
        "input_per_1m": PRICE_INPUT,
        "output_per_1m": PRICE_OUTPUT,
        "cached_input_per_1m": PRICE_CACHED_INPUT,
        "mock_billable": MOCK_BILLABLE,
        "chars_per_token": CHARS_PER_TOKEN,
        "currency": "USD",
    }


def tokens_from_text(text: str | None) -> int:
    """Грубо: кількість токенів за довжиною тексту."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def price(tokens_in: int, tokens_out: int, cached_in: int = 0) -> float:
    """Вартість за токенами. Кешовані провайдером вхідні — дешевше."""
    cached_in = min(max(cached_in, 0), tokens_in)
    cost = ((tokens_in - cached_in) * PRICE_INPUT + cached_in * PRICE_CACHED_INPUT
            + tokens_out * PRICE_OUTPUT) / 1_000_000
    return round(cost, DIGITS)


def cached_tokens(usage: dict | None) -> int:
    """`prompt_tokens_details.cached_tokens`, якщо провайдер їх дав."""
    if not usage:
        return 0
    details = usage.get("prompt_tokens_details") or {}
    value = details.get("cached_tokens") if isinstance(details, dict) else None
    return int(value or usage.get("cached_tokens") or 0)


def max_cost(prompt: str, max_tokens: int, *, provider: str | None = None) -> float:
    """Найбільша можлива вартість одного звертання: вхід за довжиною і
    повні `max_tokens` на виході. Її резервує бюджет перед звертанням."""
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0
    return price(tokens_from_text(prompt), max_tokens)


def estimate(usage: dict | None, *, provider: str | None = None, model: str | None = None,
             text: str | None = None, prompt: str | None = None) -> tuple[float | None, bool]:
    """Оцінити вартість одного звертання до провайдера.

    `usage` — те, що повернув провайдер (може бути `None`); `provider` і
    `model` — хто відповідав; `text` — текст відповіді (або та частина,
    що встигла прийти), `prompt` — текст запиту: за ними рахуємо, коли
    `usage` немає.

    Повертає пару: вартість у доларах і ознаку «це оцінка, а не
    розрахунок за фактичним `usage`». `None` — лише коли немає ні
    `usage`, ні тексту запиту.

    Ціна одна на всі моделі: запасна модель у мене та сама родина Gemini
    flash-lite; якщо запасною стане дорожча — потрібна таблиця цін за
    назвою моделі. Підставний провайдер рахується за тими самими цінами,
    якщо `MOCK_BILLABLE=1`, інакше безкоштовний.
    """
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0, False
    if usage and (usage.get("prompt_tokens") is not None or usage.get("completion_tokens") is not None):
        return price(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                     cached_tokens(usage)), False
    if prompt is None:
        return None, True
    return price(tokens_from_text(prompt), tokens_from_text(text)), True
