"""Сховище стану звернень: зберегти, прочитати, перелічити, захопити.

Що вирішив:
* JSON-файл на звернення (RUNS_DIR/<run_id>.json). Звернень мало, а файл
  можна відкрити й прочитати очима; перелік за статусом - просто читаю
  всі файли. Для тисяч звернень узяв би SQLite;
* запис атомарний: пишу в тимчасовий файл поруч і os.replace - збій
  посередині лишає старий стан, а не половину нового;
* одночасні зміни того самого звернення (оператор двічі натиснув
  «підтвердити») - справа і сховища, і workflow. Сховище дає claim:
  файл-замок, створений з O_EXCL, - це атомарно навіть між процесами.
  Хто не захопив - отримує Busy. А чи можна продовжувати звернення з
  його статусом, вирішує workflow вже під замком;
* модуль не знає ні про модель, ні про магазин, ні про кроки.
"""

import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))
STALE_LOCK = 300  # с; замок, старший за це, лишився від процесу, що впав


class Busy(Exception):
    """Звернення зараз змінює інший запит."""


def _path(run_id: str) -> Path:
    # run_id приходить з URL - не даю вийти за межі каталогу
    if not run_id or not all(c.isalnum() or c == "-" for c in run_id):
        raise KeyError(run_id)
    return RUNS_DIR / f"{run_id}.json"


def to_dict(run: Run) -> dict:
    return asdict(run)


def from_dict(data: dict) -> Run:
    data = dict(data)
    data["steps"] = [Step(**s) for s in data.get("steps", [])]
    return Run(**data)


def save(run: Run) -> None:
    """Зберегти стан звернення, замінивши попередній (атомарно)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(run.run_id)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(to_dict(run), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load(run_id: str) -> Run | None:
    """Прочитати стан звернення; None, якщо такого немає."""
    try:
        path = _path(run_id)
    except KeyError:
        return None
    if not path.exists():
        return None
    return from_dict(json.loads(path.read_text(encoding="utf-8")))


def list_runs(status: str | None = None) -> list[Run]:
    """Усі звернення, за потреби - лише з певним статусом; нові першими."""
    if not RUNS_DIR.exists():
        return []
    runs = []
    for path in RUNS_DIR.glob("*.json"):
        try:
            run = from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            continue  # чужий чи зіпсований файл не ламає черги
        if status is None or run.status == status:
            runs.append(run)
    runs.sort(key=lambda r: r.created_at or "", reverse=True)
    return runs


@contextmanager
def claim(run_id: str):
    """Захопити звернення на час зміни. Другий одночасний запит - Busy."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    lock = _path(run_id).with_suffix(".lock")
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime > STALE_LOCK:
            lock.unlink()
    except OSError:
        pass
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise Busy(run_id) from e
    os.close(fd)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
