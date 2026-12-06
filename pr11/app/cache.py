"""Кеш відповідей: однакове питання — одна оплата.

Повтори беруться звідусіль: «Повторити» без правок, пʼять натискань
поспіль, двоє операторів над одним зверненням. Кеш повертає готовий
результат, не звертаючись до провайдера, — і це видно операторові,
журналу й бюджету.

Модуль знає `Request` і `Result` з контракту провайдера і більше
нічого: ані хто питає, ані навіщо. Шлюз (`app/gateway.py`) перед
першою спробою питає `get(make_key(...))`, після вдалої генерації
кладе `put`; прапорець `fresh` у `Request.metadata` каже кеш оминути.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* що входить у ключ: усе, що впливає на відповідь (провайдер, модель,
  версія prompt, повідомлення, температура, `max_tokens`), і нічого з
  того, що не впливає (клієнт, номер чернетки, час). Канонічне подання
  — `json.dumps(..., sort_keys=True)` → `hashlib.sha256`;
* термін життя: факти звернення змінюються; що таке «застаріло» для
  чернетки — година, день? Коли видаляти прострочене — при читанні чи
  окремо;
* сховище: словник у памʼяті (зникає з перезапуском) чи файл JSON у
  `state/` (переживає, але потребує обмеження розміру й атомарного
  запису). Що робити, коли записів більше за `MAX_ENTRIES`;
* що кешувати: результат запасного варіанту? підставного провайдера?
  відповідь, у якій `finish_reason` не `stop`;
* `fresh` оминає читання — а запис? Нова чернетка після «Повторити»
  має замінити стару в кеші чи ні;
* пʼять однакових запитів одночасно промахнуться всі — чи має другий
  чекати на перший (обʼєднання запитів у польоті) і скільки;
* лічильники для `stats`: влучання, промахи, обходи, записів зараз;
  чи скидати їх із перезапуском.
"""

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
# Порожнє значення — кеш лише в памʼяті процесу.
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")
# Скільки однаковий запит чекає на такий самий, що вже генерується.
INFLIGHT_WAIT = float(os.getenv("CACHE_INFLIGHT_WAIT", "15"))

# Що з Result зберігаємо: текст і звідки він. Вартість — та, що
# заплачено за оригінал: на влучанні це «зекономлено».
_FIELDS = ("text", "provider", "model", "usage", "finish_reason", "cost", "cost_estimated")

_lock = threading.Lock()
_entries: dict[str, dict] | None = None      # ключ → {"stored_at", "result"}
_inflight: dict[str, threading.Event] = {}
_counters = {"hits": 0, "misses": 0, "bypassed": 0, "stored": 0, "saved_usd": 0.0}


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def make_key(request: Request, prompt_version: str, *, provider: str | None = None,
             model: str | None = None) -> str:
    """Ключ кешу для запиту: однакові запити — однаковий ключ, будь-яка
    відмінність у тому, що впливає на відповідь, — інший.

    Входять: провайдер, модель, версія prompt, повідомлення, температура,
    `max_tokens`. Не входять: клієнт, номер чернетки, час, `fresh` — на
    текст відповіді вони не впливають. Дата, якщо вона важлива, уже є у
    фактах звернення, тобто в повідомленнях.
    """
    data = {
        "provider": provider,
        "model": request.model or model,
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ сховище

def _load() -> dict[str, dict]:
    """Записи з файлу при першому зверненні. Битий файл — порожній кеш,
    а не падіння застосунку."""
    global _entries
    if _entries is None:
        _entries = {}
        if CACHE_FILE and Path(CACHE_FILE).exists():
            try:
                data = json.loads(Path(CACHE_FILE).read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    _entries = {k: v for k, v in data.items() if isinstance(v, dict) and "result" in v}
            except (OSError, ValueError):
                _entries = {}
    return _entries


def _save(entries: dict) -> None:
    """Атомарний запис: у тимчасовий файл, потім заміна. Перерваний запис
    не лишає напівфайлу."""
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _expired(entry: dict, now: float) -> bool:
    return now - entry.get("stored_at", 0) > TTL_SECONDS


def get(key: str, *, count: bool = True) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`.
    Коли кеш вимкнено — завжди `None`. Прострочений запис видаляється
    тут же. `count=False` — не чіпати лічильники (шлюз рахує сам, коли
    чекає на однаковий запит)."""
    if not ENABLED:
        return None
    with _lock:
        entries = _load()
        entry = entries.get(key)
        now = time.time()
        if entry is not None and _expired(entry, now):
            del entries[key]
            _save(entries)
            entry = None
        if count:
            _counters["hits" if entry else "misses"] += 1
        if entry is None:
            return None
        if count:
            _counters["saved_usd"] = round(_counters["saved_usd"] + (entry["result"].get("cost") or 0), 8)
        data = entry["result"]
    return Result(text=data["text"], provider=data["provider"], model=data["model"], usage=data.get("usage"),
                  finish_reason=data.get("finish_reason"), elapsed=0.0, cost=data.get("cost"),
                  cost_estimated=bool(data.get("cost_estimated")), cached=True)


def age(key: str) -> float | None:
    """Скільки секунд запису (для журналу)."""
    with _lock:
        entry = _load().get(key)
    return round(time.time() - entry["stored_at"], 1) if entry else None


def count(kind: str, saved: float | None = None) -> None:
    """Зарахувати влучання, промах чи обхід, коли шлюз вирішує сам."""
    with _lock:
        _counters[kind] += 1
        if saved:
            _counters["saved_usd"] = round(_counters["saved_usd"] + saved, 8)


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити.

    Прострочені записи прибираються тут; якщо записів більше за
    `MAX_ENTRIES` — видаляються найстаріші."""
    if not ENABLED:
        return
    data = {name: getattr(result, name) for name in _FIELDS}
    with _lock:
        entries = _load()
        now = time.time()
        for old in [k for k, v in entries.items() if _expired(v, now)]:
            del entries[old]
        entries.pop(key, None)
        entries[key] = {"stored_at": now, "result": data}
        while len(entries) > MAX_ENTRIES:
            oldest = min(entries, key=lambda k: entries[k]["stored_at"])
            del entries[oldest]
        _counters["stored"] += 1
        _save(entries)


# ------------------------------------------------------ запити в польоті

def claim(key: str) -> threading.Event | None:
    """Обʼєднання однакових запитів у польоті. `None` — ви перший, ідіть
    до провайдера і потім викличте `release`. Подія — такий самий запит
    уже генерується: дочекайтеся її (не довше `INFLIGHT_WAIT`) і
    перевірте кеш ще раз."""
    with _lock:
        event = _inflight.get(key)
        if event is not None:
            return event
        _inflight[key] = threading.Event()
        return None


def release(key: str) -> None:
    with _lock:
        event = _inflight.pop(key, None)
    if event is not None:
        event.set()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки. Лічильники — від
    запуску процесу; записи — з файлу, переживають перезапуск."""
    with _lock:
        now = time.time()
        entries = sum(1 for v in _load().values() if not _expired(v, now)) if ENABLED else 0
        return {**_counters, "enabled": ENABLED, "entries": entries, "inflight": len(_inflight)}


def clear() -> None:
    """Очистити все (для тестів)."""
    global _entries
    with _lock:
        _entries = {}
        _inflight.clear()
        for k in _counters:
            _counters[k] = 0.0 if k == "saved_usd" else 0
        _save(_entries)
