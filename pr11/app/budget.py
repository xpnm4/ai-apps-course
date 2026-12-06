"""Денний ліміт витрат: скільки застосунок може витратити за добу.

Обмеження частоти з ПР10 рахує запити за хвилину і не завадить
витратити місячний бюджет рівномірним потоком. Тут рахуються гроші за
день на весь застосунок. Ліній дві: мʼяка — попередження на частці
`WARN_AT` (оператор бачить, журнал отримує `WARNING`), жорстка —
відмова після вичерпання.

Модуль знає лише суму, ліміт і день. Шлюз (`app/gateway.py`) викликає
`check()` перед платним звертанням до провайдера і `record(cost)`
після нього; веб-рівень показує `status()` на сторінці.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* де перевіряти: перед кожним платним викликом у шлюзі — обовʼязково
  (влучання в кеш безкоштовне й перевірки не потребує); чи ще й до
  запуску фонової роботи, щоб оператор дізнався одразу, а не подією
  через секунду;
* що з двома одночасними викликами на залишок бюджету: обидва пройдуть
  перевірку. Резервувати очікувану вартість наперед і уточнювати після
  — чи змиритися з невеликим перевищенням;
* стан на диску: лічильник у памʼяті обнулюється з перезапуском — і
  перезапуск «поповнює» бюджет. Файл у `state/` з датою і сумою,
  атомарний запис, як у ПР9;
* межа доби: за яким часом — локальним чи UTC; коли саме відновлюється
  ліміт і як це сказати операторові (`resets_at`);
* чернетка, яка вже генерується, коли бюджет вичерпався посеред неї:
  дати завершити чи перервати;
* вартість `None` (не визначено): рахувати як нуль, як оцінку, чи
  відмовляти, бо не знаємо, скільки витратили.
"""

import datetime
import json
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

from . import telemetry

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")
# Межа доби — за київським часом: оператори працюють за ним, і «ліміт
# відновиться о 00:00» має означати їхню північ, а не UTC.
TIMEZONE = os.getenv("BUDGET_TIMEZONE", "Europe/Kyiv")

log = logging.getLogger("app.budget")

_lock = threading.Lock()
_state: dict | None = None     # {"day", "spent", "calls", "warned", "exceeded"}
_reserved = 0.0                # зарезервовано звертаннями, що зараз ідуть


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `spent`, `limit` — у доларах; `resets_at` —
    коли ліміт відновиться, у форматі ISO."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
                         f"відновиться {resets_at}")
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at

    def message(self) -> str:
        """Пояснення для оператора: вичерпано зовсім чи залишку не вистачить
        на ще одну чернетку (резерв — найбільша можлива вартість)."""
        at = self.resets_at[11:16] if len(self.resets_at) >= 16 else self.resets_at
        if self.spent >= self.limit:
            return f"Денний ліміт витрат на модель ({self.limit:g} $) вичерпано. Відновиться о {at}."
        return (f"Денний ліміт витрат на модель ({self.limit:g} $) майже вичерпано: залишку "
                f"{max(self.limit - self.spent, 0):.4f} $ не вистачить на ще одну чернетку. Відновиться о {at}.")

    def seconds_left(self) -> int:
        """Скільки секунд до відновлення — для `Retry-After`."""
        reset = datetime.datetime.fromisoformat(self.resets_at)
        return max(1, int((reset - _now()).total_seconds()) + 1)


def _tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(TIMEZONE)
    except Exception:  # noqa: BLE001 — немає бази часових поясів: місцевий час машини
        return None


def _now() -> datetime.datetime:
    tz = _tz()
    return datetime.datetime.now(tz) if tz else datetime.datetime.now().astimezone()


def _today() -> str:
    return _now().date().isoformat()


def _resets_at() -> str:
    now = _now()
    midnight = datetime.datetime.combine(now.date() + datetime.timedelta(days=1), datetime.time(0),
                                         tzinfo=now.tzinfo)
    return midnight.isoformat(timespec="seconds")


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE, "timezone": TIMEZONE}


def _fresh(day: str) -> dict:
    return {"day": day, "spent": 0.0, "calls": 0, "warned": False, "exceeded": False}


def _load() -> dict:
    """Стан дня з файлу. Новий день — новий лічильник. Битий файл не
    обнуляє бюджет мовчки: краще почати з нуля і записати це в журнал,
    ніж упасти."""
    global _state
    today = _today()
    if _state is None:
        _state = _fresh(today)
        if BUDGET_FILE and Path(BUDGET_FILE).exists():
            try:
                data = json.loads(Path(BUDGET_FILE).read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("spent"), (int, float)):
                    _state = {**_fresh(data.get("day", today)), **data}
            except (OSError, ValueError):
                telemetry.event(log, logging.ERROR, "budget.file_broken", detail=BUDGET_FILE)
    if _state["day"] != today:
        _state = _fresh(today)
        _save()
    return _state


def _save() -> None:
    if not BUDGET_FILE or _state is None:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def check(expected_cost: float | None = None) -> float:
    """Переконатися, що платний виклик ще дозволений; інакше підняти
    `BudgetExceeded`.

    `expected_cost` — найбільша можлива вартість звертання; вона
    резервується, поки звертання йде, тож два одночасні звертання на
    останні копійки не пройдуть обидва. Повертає зарезервовану суму —
    її треба передати в `record` (або `release`, якщо звертання не
    відбулося)."""
    global _reserved
    expected = max(expected_cost or 0.0, 0.0)
    with _lock:
        state = _load()
        if state["spent"] + _reserved + expected > DAILY_USD or state["spent"] >= DAILY_USD:
            resets = _resets_at()
            telemetry.event(log, logging.WARNING, "budget.rejected", spent=round(state["spent"], 6),
                            limit=DAILY_USD, reserved=round(_reserved + expected, 6), resets_at=resets)
            raise BudgetExceeded(state["spent"], DAILY_USD, resets)
        _reserved += expected
        return expected


def release(reserved: float) -> None:
    """Зняти резерв без списання."""
    global _reserved
    with _lock:
        _reserved = max(0.0, _reserved - (reserved or 0.0))


def record(cost: float | None, reserved: float = 0.0) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня і зняти
    резерв. `None` (вартість не визначено) не буває — шлюз завжди дає
    хоча б оцінку; на всяк випадок рахуємо резерв, тобто найгірше."""
    global _reserved
    with _lock:
        state = _load()
        _reserved = max(0.0, _reserved - (reserved or 0.0))
        amount = cost if cost is not None else reserved
        state["spent"] = round(state["spent"] + (amount or 0.0), 8)
        state["calls"] += 1
        share = state["spent"] / DAILY_USD if DAILY_USD else 1.0
        if share >= WARN_AT and not state["warned"]:
            state["warned"] = True
            telemetry.event(log, logging.WARNING, "budget.warning", spent=round(state["spent"], 6),
                            limit=DAILY_USD, share=round(share, 3), day=state["day"])
        if state["spent"] >= DAILY_USD and not state["exceeded"]:
            state["exceeded"] = True
            telemetry.event(log, logging.ERROR, "budget.exceeded", spent=round(state["spent"], 6),
                            limit=DAILY_USD, day=state["day"], resets_at=_resets_at())
        _save()


def status(min_call: float = 0.0) -> dict:
    """Стан для `GET /api/usage` і сторінки. `exceeded` — витрачено весь
    ліміт або залишку не вистачає на одне звертання (`min_call`)."""
    with _lock:
        state = _load()
        spent = state["spent"]
        remaining = max(0.0, DAILY_USD - spent)
        return {
            "day": state["day"],
            "spent": round(spent, 6),
            "limit": DAILY_USD,
            "remaining": round(remaining, 6),
            "reserved": round(_reserved, 6),
            "calls": state["calls"],
            "warning": DAILY_USD > 0 and spent / DAILY_USD >= WARN_AT,
            "exceeded": spent >= DAILY_USD or remaining - _reserved < min_call,
            "resets_at": _resets_at(),
        }


def reset(spent: float = 0.0) -> None:
    """Почати день наново (для тестів і сценаріїв)."""
    global _state, _reserved
    with _lock:
        _state = _fresh(_today())
        _state["spent"] = spent
        _reserved = 0.0
        _save()
