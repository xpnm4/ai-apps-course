"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих був у каркасі, поділ на фрагменти - мій (див. split).
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Розмір і перекриття - у символах. 600 символів це приблизно 150-200 токенів,
# менше за ліміт моделі (512), і зазвичай один розділ або його частина.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def _units(block):
    """Розбити абзац на одиниці, які не можна різати: пункт списку
    (разом з рядками-продовженнями), рядок таблиці або речення звичайного тексту."""
    lines = block.splitlines()
    if any(l.lstrip().startswith(("- ", "* ", "|")) for l in lines):
        units = []
        for line in lines:
            if line.lstrip().startswith(("- ", "* ", "|")) or not units:
                units.append(line)
            else:
                units[-1] += "\n" + line
        return units
    return re.split(r"(?<=[.!?])\s+", block)


def _pack(units, size, overlap, sep):
    """Скласти одиниці у шматки до size символів; overlap - скільки символів
    з кінця попереднього шматка повторити на початку наступного."""
    pieces, cur = [], []
    for unit in units:
        if cur and len(sep.join(cur + [unit])) > size:
            pieces.append(sep.join(cur))
            tail = []
            for u in reversed(cur):
                if len(sep.join([u] + tail)) > overlap:
                    break
                tail.insert(0, u)
            cur = tail
        cur.append(unit)
    if cur:
        pieces.append(sep.join(cur))
    return pieces


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Поділ: спочатку за заголовками ## (розділ - природна межа, він про одне).
    Якщо розділ довший за CHUNK_SIZE - ділю за абзацами, а дуже довгий абзац -
    за пунктами списку / рядками таблиці / реченнями. У таблиці шапка
    повторюється в кожному шматку, щоб рядок був зрозумілий без сусідів.

    До тексту фрагмента додаю назву документа і заголовок розділу: без цього
    "утримуйте кнопку 10 секунд" не каже, про який пристрій ідеться.
    """
    title = metadata.get("title") or source
    sections = []
    heading = ""
    buf = []
    for line in text.splitlines():
        if line.startswith("# "):
            continue  # заголовок документа = title
        if line.startswith("## "):
            if "\n".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if "\n".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))

    chunks = []
    for heading, body in sections:
        prefix = f"{title}. {heading}\n" if heading else f"{title}\n"
        room = max(CHUNK_SIZE - len(prefix), 200)
        if len(body) <= room:
            parts = [body]
        else:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            units = []
            for p in paragraphs:
                if len(p) <= room:
                    units.append(p)
                    continue
                lines = p.splitlines()
                if lines[0].lstrip().startswith("|") and len(lines) > 2:
                    # таблиця: шапка (2 рядки) + рядки, шапку повторюю
                    head, rows = "\n".join(lines[:2]), lines[2:]
                    for piece in _pack(rows, room - len(head) - 1, 0, "\n"):
                        units.append(head + "\n" + piece)
                else:
                    units.extend(_pack(_units(p), room, CHUNK_OVERLAP, "\n" if "\n- " in "\n" + p else " "))
            parts = _pack(units, room, CHUNK_OVERLAP, "\n\n")
        for part in parts:
            meta = dict(metadata)
            meta["heading"] = heading
            meta["chunk"] = len(chunks)
            chunks.append(Chunk(text=prefix + part, source=source, metadata=meta))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
