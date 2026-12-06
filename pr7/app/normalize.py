"""Приведення значень до одного вигляду: суми, дати, IBAN, коди, назви.

Модель переписує значення як надруковано ("12 570,00", "3 вересня 2026 р."),
а правила й порівняння з expected.json працюють з Decimal і date.
Тим самим модулем користується eval/run_eval.py, щоб порівнювати однаково.
"""

import re
from datetime import date
from decimal import Decimal, InvalidOperation


class FormatError(ValueError):
    """Значення не вдалося розібрати як суму чи дату."""


MONTHS = {
    "січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
    "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12,
}

_SPACES = re.compile(r"[\s   ]+")


def money(value) -> Decimal:
    """'12 570,00', '12570.00', '1,234.50', '12570 грн' -> Decimal('12570.00')."""
    if value is None:
        raise FormatError("порожнє значення")
    s = str(value).lower().replace("грн", "").replace("uah", "")
    s = _SPACES.sub("", s).rstrip(".")
    if "," in s and "." in s:
        # десятковий роздільник - той, що останній
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        # "1,5" і "12570,00" - десяткова кома; "1,234" - роздільник тисяч
        s = s.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", s) else s.replace(",", ".")
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        raise FormatError(f"не сума: {value!r}")
    try:
        return Decimal(s)
    except InvalidOperation as e:
        raise FormatError(f"не сума: {value!r}") from e


def vat(value) -> Decimal:
    """ПДВ: у неплатника надруковано «без ПДВ» або прочерк - це нуль."""
    if value is not None and ("без пдв" in str(value).lower() or str(value).strip() in ("-", "—")):
        return Decimal("0")
    return money(value)


def money_str(d: Decimal) -> str:
    return f"{d:.2f}"


def number_str(d: Decimal) -> str:
    """Кількість: 20 -> '20', 1.50 -> '1.5'."""
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def parse_date(value) -> date:
    """'2026-09-03', '03.09.2026', '3 вересня 2026 р.' -> date. Неіснуюча дата - FormatError."""
    if value is None:
        raise FormatError("порожнє значення")
    # крапку в кінці речення модель теж переписує: "до 10.09.2026."
    s = _SPACES.sub(" ", str(value)).strip().lower().rstrip(".,;")
    try:
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        m = re.fullmatch(r"(\d{1,2})[./](\d{1,2})[./](\d{4})( ?р\.?)?", s)
        if m:
            return date(int(m[3]), int(m[2]), int(m[1]))
        m = re.fullmatch(r"«?(\d{1,2})»? ([а-яіїєґ]+) (\d{4})( ?р(оку)?\.?)?", s)
        if m and m[2] in MONTHS:
            return date(int(m[3]), MONTHS[m[2]], int(m[1]))
    except ValueError as e:  # 31.02 і подібне
        raise FormatError(f"неіснуюча дата: {value!r}") from e
    raise FormatError(f"не дата: {value!r}")


def iban(value) -> str:
    return _SPACES.sub("", str(value or "")).upper()


def code(value) -> str:
    return re.sub(r"\D", "", str(value or ""))


def name(value) -> str:
    """Для порівняння назв: регістр, апострофи, лапки, пробіли."""
    s = str(value or "").lower()
    s = re.sub(r"[ʼ’'`‘]", "ʼ", s)
    s = re.sub(r"[«»\"“”„]", "", s)
    return _SPACES.sub(" ", s).strip()
