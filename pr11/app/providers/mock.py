"""Підставний провайдер: поводиться як справжній, але без мережі й
ключа — і збоїть тоді, коли ви просите.

Навіщо він потрібен:

* застосунок запускається й демонструється без ключа і без доступу до
  провайдера — у поїзді, на захисті, в автоматичних тестах;
* збої відтворюються на вимогу. Дочекатися справжнього 429 чи обриву
  посеред streaming можна довго; тут вони стаються за налаштуванням;
* безкоштовний ліміт ключа не витрачається на перевірку кнопок.

Поводитися він має так само, як справжній: ті самі `Result`, `Chunk`,
`ProviderError`; фрагменти — із затримкою, а не всі одразу, інакше
сторінка не покаже, як виглядає streaming. Текст відповіді не мусить
бути розумним — досить правдоподібного: у `samples/requests.json` для
кожного звернення є `reply_example`, а яке саме звернення зараз
обробляється, видно з `Request.metadata`.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* звідки текст: `reply_example` за `metadata["request_id"]`, щось
  складене з останнього повідомлення користувача чи сталий рядок — і
  що робити, коли звернення невідоме;
* як відтворити кожен вид збою з `MOCK_FAILURE_KIND`: `timeout` —
  мовчати довше за таймаут чи одразу підняти `ProviderError("timeout")`?
  Перше чесніше, бо перевіряє ваш таймаут, а не лише обробку помилки;
  `rate_limit` — з яким `retry_after`; `mid_stream` — обрив після
  кількох фрагментів, коли частину тексту вже показано;
* випадковість: `MOCK_FAILURE_RATE=0.3` дає різні прогони — зручно для
  демонстрації, незручно для тестів. Чи потрібен спосіб зробити збій
  детермінованим (наприклад, через `metadata`);
* чи має підставний провайдер поважати скасування: якщо споживач
  перестав читати фрагменти, затримки мають припинитися.

Значення нижче читаються з `.env`; їхній зміст описано в
`.env.example`.
"""

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")
# Скільки секунд просить зачекати «429» підставного провайдера.
RETRY_AFTER = float(os.getenv("MOCK_RETRY_AFTER", "2"))
# Після скількох фрагментів обривається потік при mid_stream.
BREAK_AFTER = 5

KINDS = ("timeout", "rate_limit", "unavailable", "auth", "mid_stream")

SAMPLES_FILE = Path(__file__).resolve().parent.parent.parent / "samples" / "requests.json"
_examples = {s["id"]: s["reply_example"] for s in json.loads(SAMPLES_FILE.read_text(encoding="utf-8"))}

FALLBACK_TEXT = ("Добрий день! Дякуємо за звернення. Ми перевірили ваше питання і невдовзі надішлемо "
                 "відповідь з усіма подробицями. З повагою, служба підтримки «Сузірʼя».")


def _tokens(text: str) -> int:
    """Правдоподібно для української: у справжньої моделі ~2.7 символу на
    токен (див. сценарій 17 ПР11), тож і вартість підставного схожа."""
    return max(1, round(len(text) / 2.7))


def _pieces(text: str) -> list[str]:
    """Розбити текст на фрагменти по 2–4 слова, як приходить streaming."""
    words = text.split(" ")
    pieces, i = [], 0
    while i < len(words):
        n = random.randint(2, 4)
        pieces.append(" ".join(words[i:i + n]) + (" " if i + n < len(words) else ""))
        i += n
    return pieces


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу.

    Текст — `reply_example` звернення з `metadata["request_id"]`, для
    невідомого — загальна відповідь. Збій вирішується один раз на
    спробу: з імовірністю `FAILURE_RATE` стається `FAILURE_KIND`.
    Для тестів вид збою можна задати прямо: `metadata["mock_failure"]`.

    Затримки перериваються, якщо шлюз передав у `metadata["abort"]`
    подію і встановив її (спробу кинули через таймаут чи скасування).
    """

    name = "mock"
    model = "mock-1"

    def _failure(self, request: Request) -> str | None:
        forced = request.metadata.get("mock_failure")
        if forced:
            return forced
        if FAILURE_RATE > 0 and random.random() < FAILURE_RATE:
            return FAILURE_KIND
        return None

    @staticmethod
    def _sleep(request: Request, seconds: float) -> None:
        abort = request.metadata.get("abort")
        if isinstance(abort, threading.Event):
            if abort.wait(seconds):
                raise ProviderError("cancelled", "Спробу перервано.", detail="mock: abort")
        else:
            time.sleep(seconds)

    def _text(self, request: Request) -> str:
        return _examples.get(request.metadata.get("request_id"), FALLBACK_TEXT)

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        failure = self._failure(request)
        if failure == "auth":
            raise ProviderError("auth", "Ключ доступу до моделі невірний або протермінований.",
                                detail="mock: 401")
        if failure == "rate_limit":
            raise ProviderError("rate_limit", "Перевищено ліміт запитів до моделі.", retryable=True,
                                retry_after=RETRY_AFTER, detail=f"mock: 429, retry-after {RETRY_AFTER:g}")
        if failure == "timeout":
            # Мовчимо довше за таймаут спроби — так перевіряється таймаут
            # шлюзу, а не лише обробка помилки. Якщо шлюз нас не перерве,
            # через певний час «спрацює таймаут SDK».
            wait = float(request.metadata.get("timeout") or 20) + 5
            self._sleep(request, wait)
            raise ProviderError("timeout", "Модель не відповіла вчасно.", retryable=True,
                                detail=f"mock: мовчання {wait:g} с")
        self._sleep(request, FIRST_DELAY_MS / 1000)
        if failure == "unavailable":
            raise ProviderError("unavailable", "Модель тимчасово недоступна.", retryable=True,
                                detail="mock: 503")
        text = self._text(request)
        pieces = _pieces(text)
        for n, piece in enumerate(pieces):
            if n:
                self._sleep(request, DELAY_MS / 1000)
            if failure == "mid_stream" and n == BREAK_AFTER:
                raise ProviderError("unavailable", "Зʼєднання з моделлю обірвалося посеред відповіді.",
                                    retryable=True, detail=f"mock: обрив після {BREAK_AFTER} фрагментів")
            yield Chunk(text=piece)
        prompt = sum(_tokens(m.get("content", "")) for m in request.messages)
        completion = _tokens(text)
        yield Chunk(text="", usage={"prompt_tokens": prompt, "completion_tokens": completion,
                                    "total_tokens": prompt + completion}, finish_reason="stop")

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком — після тих самих затримок і з
        тими самими збоями, що й у `stream`."""
        started = time.perf_counter()
        parts, usage, finish = [], None, None
        for chunk in self.stream(request):
            parts.append(chunk.text)
            usage = chunk.usage or usage
            finish = chunk.finish_reason or finish
        return Result(text="".join(parts), provider=self.name, model=self.model, usage=usage,
                      finish_reason=finish, elapsed=round(time.perf_counter() - started, 3))
