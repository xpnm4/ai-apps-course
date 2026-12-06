"""Журнал застосунку: структуровані записи й ідентифікатор запиту.

Тут дано готовим плумбінг, який не є предметом роботи:

* `request_id_var` — контекстна змінна з ідентифікатором поточного
  HTTP-запиту. Проміжний шар у `app/main.py` ставить її на вході й
  повертає значення клієнтові в заголовку `X-Request-ID`;
* `JsonFormatter` — кожен запис журналу стає одним рядком JSON: час,
  рівень, назва логера, подія (повідомлення) і всі поля, передані через
  `extra={...}`; ідентифікатор запиту підставляється з контексту, якщо
  його не передали явно;
* `setup()` — журнал у файл `LOG_FILE` (формат JSON lines) і коротко
  в консоль; рівень — `LOG_LEVEL`.

Чого тут немає — рішень про те, що записувати: які події, на якому
рівні, з якими полями, і чого в записах не має бути ніколи. Це і є
робота; перелік рішень — у розділі 2 практичної роботи та в докстрінгах
модулів, які ці записи роблять (`gateway.py`, `jobs.py`, `main.py`).

Як записувати:

    import logging
    log = logging.getLogger("app.gateway")
    log.info("llm.attempt", extra={"draft_id": d, "attempt": 1, "provider": "openai"})

Подія — у повідомленні, подробиці — в `extra`; у рядок JSON вони
потрапляють як є. Не передавайте в `extra` ключі, які є в самого
`LogRecord` (`name`, `msg`, `args`, `levelname`, `message`, …): `logging`
на це підіймає `KeyError`.

Ідентифікатор запиту і фоновий потік. Контекстна змінна діє в потоці,
що обробляє HTTP-запит; у потоці фонової задачі вона порожня. Або
передайте ідентифікатор явно і кладіть у `extra` кожного запису, або
запускайте роботу в копії контексту:

    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(work, draft)).start()
"""

import contextvars
import datetime
import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

LOG_FILE = Path(os.getenv("LOG_FILE", "logs/app.jsonl"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Ідентифікатор поточного HTTP-запиту; ставить проміжний шар у main.py.
request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def settings() -> dict:
    return {"log_file": LOG_FILE.as_posix(), "log_level": LOG_LEVEL}


# Поля, які є в кожному LogRecord; усе інше в record.__dict__ — це `extra`.
_STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


def _extra(record: logging.LogRecord) -> dict:
    return {k: v for k, v in record.__dict__.items()
            if k not in _STANDARD and not k.startswith("_")}


class JsonFormatter(logging.Formatter):
    """Один запис — один рядок JSON."""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        extra = _extra(record)
        request_id = extra.pop("request_id", None) or request_id_var.get()
        if request_id:
            data["request_id"] = request_id
        data.update(extra)
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Коротко для консолі: час, рівень, подія, поля."""

    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        fields = " ".join(f"{k}={v}" for k, v in _extra(record).items())
        line = f"{stamp} {record.levelname:<7} {record.getMessage()}  {fields}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup() -> None:
    """Налаштувати кореневий логер: файл JSON lines + консоль. Повторний
    виклик (наприклад, під `--reload`) нічого не додає."""
    root = logging.getLogger()
    if getattr(root, "_pr11_configured", False):
        return
    root._pr11_configured = True  # type: ignore[attr-defined]
    root.setLevel(LOG_LEVEL)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(ConsoleFormatter())
    root.addHandler(console)

    # Журнал доступу uvicorn — текстовий і дублює запис `http.request`
    # з проміжного шару; вимикаємо, щоб у консолі не було двох рядків
    # на кожен запит.
    logging.getLogger("uvicorn.access").disabled = True


# ---------------------------------------------------------------- що пишемо

# Поля, які можуть потрапити в журнал. Усе інше `event()` відкидає і
# записує лише назву відкинутого поля — щоб помилка в коді не винесла в
# журнал текст звернення, факти чи ключ. Імен, номерів замовлень, тексту
# клієнта й чернетки тут немає і не буде: лише ідентифікатори, числа,
# види збоїв.
ALLOWED = {
    # хто і що
    "request_id", "draft_id", "sample_id", "client", "fresh", "prompt_version", "prompt_hash",
    "prompt_chars", "facts",
    # спроби
    "attempt", "max_attempts", "attempts", "provider", "model", "fallback", "status", "kind",
    "retryable", "retry_in", "retry_after", "detail", "queue_wait", "waiting", "first_token",
    "duration", "text_chars", "finish_reason", "warnings",
    # токени й гроші
    "tokens_in", "tokens_out", "cached_tokens", "cost", "cost_estimated", "reserved",
    # кеш
    "cached", "cache_key", "age", "saved_cost", "entries", "waited",
    # бюджет
    "day", "spent", "limit", "remaining", "share", "resets_at",
    # HTTP
    "method", "path", "duration_ms", "http_status", "error_kind",
}

# Схоже на ключ доступу чи токен: довгий рядок без пробілів.
_SECRET = re.compile(r"[A-Za-z0-9_\-]{30,}")


def scrub(text: str | None, limit: int = 200) -> str | None:
    """Технічний опис збою для журналу: без ключа й обрізаний."""
    if text is None:
        return None
    key = os.getenv("LLM_API_KEY")
    if key:
        text = text.replace(key, "***")
    return _SECRET.sub("***", str(text))[:limit]


def event(logger: logging.Logger, level: int, name: str, **fields) -> None:
    """Записати подію `name` лише з дозволеними полями. `None` не пишемо."""
    clean = {k: v for k, v in fields.items() if k in ALLOWED and v is not None}
    dropped = sorted(k for k in fields if k not in ALLOWED)
    if dropped:
        clean["dropped"] = dropped
    if "detail" in clean:
        clean["detail"] = scrub(clean["detail"])
    logger.log(level, name, extra=clean)
