"""Програмні правила: перевірка змісту вилучених даних.

На вході - словник, що пройшов схему, на виході - перелік проблем.
Про модель і веб-рівень модуль не знає.

Що вирішив:
* гроші рахую в Decimal, округлення ROUND_HALF_UP до копійки;
* рядок: кількість × ціна = сума з допуском 0.01 (ціна сама округлена
  до копійки, більшої розбіжності при чесному рахунку не буває);
  підсумки (сума рядків = разом без ПДВ, разом + ПДВ = до сплати) - точно;
* ПДВ 20 % ± 0.01 для платника ПДВ (за довідником), у неплатника - 0;
* правило не перевіряю, якщо потрібного поля немає: про відсутнє поле
  вже каже missing_required, а дві проблеми про одне - шум;
* помилка (error) - документ іде людині; попередження (warning) -
  тільки показується: протермінований строк, трохи інша назва при
  правильному коді.
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from . import normalize
from .normalize import FormatError

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"

REQUIRED = ["number", "date", "supplier.name", "supplier.code", "supplier.iban",
            "buyer.name", "buyer.code", "total_without_vat", "vat", "total"]
MONEY_FIELDS = ["total_without_vat", "vat", "total"]
CENT = Decimal("0.01")
VAT_RATE = Decimal("0.20")


@dataclass
class Issue:
    """field - шлях до поля (supplier.iban, items.1.amount), rule - назва
    правила, message - пояснення для людини, severity - error або warning."""

    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


def get(doc: dict, path: str):
    cur = doc
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def edrpou_ok(code: str) -> bool:
    digits = [int(c) for c in code]
    n = int(code)
    w = [7, 1, 2, 3, 4, 5, 6] if 30000000 <= n <= 60000000 else [1, 2, 3, 4, 5, 6, 7]
    r = sum(d * k for d, k in zip(digits[:7], w)) % 11
    if r >= 10:
        r = sum(d * (k + 2) for d, k in zip(digits[:7], w)) % 11
        if r >= 10:
            r = 0
    return r == digits[7]


def rnokpp_ok(code: str) -> bool:
    digits = [int(c) for c in code]
    w = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    return sum(d * k for d, k in zip(digits[:9], w)) % 11 % 10 == digits[9]


def iban_ok(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in s)) % 97 == 1


def _mask(iban: str) -> str:
    return f"{iban[:4]}…{iban[-4:]}" if len(iban) > 8 else iban


def check(document: dict) -> list[Issue]:
    """Порожній перелік - правила нічого не знайшли, а не "прочитано правильно"."""
    company, suppliers = load_reference()
    issues: list[Issue] = []

    def add(field, rule, message, severity="error"):
        issues.append(Issue(field, rule, message, severity))

    unreadable = set(document.get("unreadable") or [])

    # --- тип документа
    dtype = document.get("document_type")
    if _empty(dtype):
        add("document_type", "missing_required", "Тип документа не прочитано.")
    elif "рахунок" not in dtype.lower() or "накладн" in dtype.lower():
        add("document_type", "document_type", f"Це не рахунок на оплату, а «{dtype}».")

    # --- обовʼязкові поля
    for path in REQUIRED:
        if _empty(get(document, path)):
            why = "є на знімку, але не читається" if path in unreadable else "немає в документі або на знімку"
            add(path, "missing_required", f"Обовʼязкове поле {why}.")
    items = document.get("items") or []
    if not items:
        add("items", "missing_required", "Позицій не знайдено.")

    # --- суми й кількості: розбираю, нерозбірливе - format
    def parse(path, kind="money"):
        value = get(document, path)
        if _empty(value):
            return None
        try:
            return normalize.vat(value) if path == "vat" else normalize.money(value)
        except FormatError:
            add(path, "format", f"Не вдалося розібрати {'суму' if kind == 'money' else 'кількість'}: «{value}».")
            return None

    totals = {f: parse(f) for f in MONEY_FIELDS}
    amounts = []
    for i, _ in enumerate(items):
        q = parse(f"items.{i}.quantity", "qty")
        p = parse(f"items.{i}.price")
        a = parse(f"items.{i}.amount")
        amounts.append(a)
        if q is not None and p is not None and a is not None:
            expected = (q * p).quantize(CENT, rounding=ROUND_HALF_UP)
            if abs(expected - a) > CENT:
                add(f"items.{i}.amount", "arithmetic_line",
                    f"Рядок {i + 1}: {normalize.number_str(q)} × {p:.2f} = {expected:.2f}, а в документі {a:.2f}.")

    wo, vat, total = totals["total_without_vat"], totals["vat"], totals["total"]
    if wo is not None and items and all(a is not None for a in amounts):
        s = sum(amounts, Decimal(0))
        if s != wo:
            add("total_without_vat", "arithmetic_total", f"Сума рядків {s:.2f}, а «разом без ПДВ» {wo:.2f}.")
    if wo is not None and vat is not None and total is not None and wo + vat != total:
        add("total", "arithmetic_total", f"{wo:.2f} + ПДВ {vat:.2f} = {wo + vat:.2f}, а до сплати {total:.2f}.")

    # --- постачальник за довідником (потрібен і для ПДВ)
    s_code = normalize.code(get(document, "supplier.code"))
    ref = next((s for s in suppliers if s["code"] == s_code), None) if s_code else None
    if wo is not None and vat is not None:
        payer = ref["vat_payer"] if ref else vat != 0
        if payer:
            expected_vat = (wo * VAT_RATE).quantize(CENT, rounding=ROUND_HALF_UP)
            if abs(expected_vat - vat) > CENT:
                add("vat", "arithmetic_vat", f"ПДВ 20 % від {wo:.2f} = {expected_vat:.2f}, а в документі {vat:.2f}.")
        elif vat != 0:
            add("vat", "arithmetic_vat", f"Постачальник не платник ПДВ, а ПДВ у документі {vat:.2f}.")

    # --- дати
    def parse_date(path):
        value = get(document, path)
        if _empty(value):
            return None
        try:
            return normalize.parse_date(value)
        except FormatError:
            add(path, "format", f"Не вдалося розібрати дату: «{value}».")
            return None

    d, until = parse_date("date"), parse_date("valid_until")
    today = date.today()
    if d and d > today:
        add("date", "date_future", f"Дата рахунку {d:%d.%m.%Y} — у майбутньому.")
    if d and until and until < d:
        add("valid_until", "date_order", f"Строк дії {until:%d.%m.%Y} раніший за дату рахунку {d:%d.%m.%Y}.")
    if until and until < today:
        add("valid_until", "date_expired", f"Строк дії рахунку минув {until:%d.%m.%Y}.", "warning")

    # --- коди
    for path in ("supplier.code", "buyer.code"):
        raw = get(document, path)
        if _empty(raw):
            continue
        c = normalize.code(raw)
        if len(c) == 8:
            if not edrpou_ok(c):
                add(path, "code_checksum", f"Код ЄДРПОУ {c} не проходить перевірку контрольного розряду.")
        elif len(c) == 10:
            if not rnokpp_ok(c):
                add(path, "code_checksum", f"РНОКПП {c} не проходить перевірку контрольного розряду.")
        else:
            add(path, "code_format", f"Код «{raw}» — не 8 цифр ЄДРПОУ і не 10 цифр РНОКПП.")

    # --- IBAN
    iban = normalize.iban(get(document, "supplier.iban"))
    iban_valid = False
    if iban:
        if not re.fullmatch(r"UA\d{27}", iban):
            add("supplier.iban", "iban_format", f"IBAN «{iban}» не має формату UA + 27 цифр.")
        elif not iban_ok(iban):
            add("supplier.iban", "iban_checksum", "Контрольне число IBAN не сходиться — у номері помилка.")
        else:
            iban_valid = True

    # --- покупець
    b_code = normalize.code(get(document, "buyer.code"))
    if b_code:
        b_name = get(document, "buyer.name")
        if b_code != company["code"]:
            add("buyer.code", "buyer",
                f"Рахунок виставлено не нам: покупець «{b_name}», код {b_code}; наш код {company['code']}.")
        elif not _empty(b_name) and normalize.name(b_name) != normalize.name(company["name"]):
            add("buyer.name", "buyer_name", f"Код наш, але назва покупця «{b_name}» відрізняється від «{company['name']}».",
                "warning")

    # --- постачальник
    if s_code:
        if ref is None:
            add("supplier.code", "supplier_unknown", f"Постачальника з кодом {s_code} немає в довіднику — договору немає.")
        else:
            if iban and iban != ref["iban"]:
                add("supplier.iban", "iban_registry",
                    f"IBAN {_mask(iban)} не збігається з довідником ({_mask(ref['iban'])})"
                    + ("" if iban_valid else ", до того ж він некоректний")
                    + ". Нові реквізити приймаються тільки після підтвердження іншим каналом — дзвінком за відомим номером.")
            s_name = get(document, "supplier.name")
            if not _empty(s_name) and normalize.name(s_name) != normalize.name(ref["name"]):
                add("supplier.name", "supplier_name",
                    f"Назва «{s_name}» відрізняється від довідника «{ref['name']}».", "warning")

    return issues


def normalized(document: dict) -> dict:
    """Той самий словник, але дати ISO, суми '12570.00', IBAN без пробілів,
    коди цифрами. Що не розібралося - лишаю як є (правило format про це скаже)."""
    doc = json.loads(json.dumps(document))

    def fix(holder, key, fn):
        value = holder.get(key)
        if _empty(value):
            return
        try:
            holder[key] = fn(value)
        except FormatError:
            pass

    for key in ("date", "valid_until"):
        fix(doc, key, lambda v: normalize.parse_date(v).isoformat())
    for key in MONEY_FIELDS:
        parse = normalize.vat if key == "vat" else normalize.money
        fix(doc, key, lambda v, parse=parse: normalize.money_str(parse(v)))
    for party in ("supplier", "buyer"):
        if isinstance(doc.get(party), dict):
            fix(doc[party], "code", lambda v: normalize.code(v) or v)
    if isinstance(doc.get("supplier"), dict):
        fix(doc["supplier"], "iban", normalize.iban)
    for item in doc.get("items") or []:
        fix(item, "quantity", lambda v: normalize.number_str(normalize.money(v)))
        fix(item, "price", lambda v: normalize.money_str(normalize.money(v)))
        fix(item, "amount", lambda v: normalize.money_str(normalize.money(v)))
    return doc
