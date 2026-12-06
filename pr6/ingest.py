"""Побудова індексу з колекції документів.

Запуск із папки pr5:
    python ingest.py

Читає `docs/`, ділить документи на фрагменти, рахує вектори й зберігає
індекс на диск. Виконується один раз після кожної зміни колекції, моделі
або правила поділу — застосунок при старті лише читає готовий індекс.

Поруч з векторами зберігається назва моделі, префікси і параметри поділу
(index/meta.json), щоб застосунок міг перевірити, що індекс підходить.
"""

import sys
import time
from collections import Counter
from datetime import datetime

from app import documents, embeddings, index


def main() -> int:
    started = time.perf_counter()
    docs = documents.load_documents()
    print(f"Документів: {len(docs)}")

    chunks = documents.load_chunks()
    per_doc = Counter(chunk.source for chunk in chunks)
    lengths = [len(chunk.text) for chunk in chunks]
    print(f"Фрагментів: {len(chunks)}")
    if chunks:
        print(f"  довжина, символів: min {min(lengths)}, "
              f"середня {sum(lengths) // len(lengths)}, max {max(lengths)}")
        for source, count in sorted(per_doc.items()):
            print(f"  {count:3d}  {source}")

    print(f"Модель: {embeddings.MODEL_NAME} (префікси: {'так' if embeddings.USE_PREFIXES else 'ні'})")
    t_embed = time.perf_counter()
    vectors = embeddings.embed_passages([chunk.text for chunk in chunks])
    print(f"Вектори: {vectors.shape[0]} × {vectors.shape[1]} "
          f"за {time.perf_counter() - t_embed:.1f} с")

    # що ще зберегти поруч з векторами, щоб через місяць знати, як їх отримано
    extra = {
        "prefixes": embeddings.USE_PREFIXES,
        "chunk_size": documents.CHUNK_SIZE,
        "chunk_overlap": documents.CHUNK_OVERLAP,
        "documents": len(docs),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    built = index.build(chunks, vectors, embeddings.MODEL_NAME, extra)
    index.save(built)
    print(f"Індекс збережено у {index.INDEX_DIR} "
          f"({time.perf_counter() - started:.1f} с загалом)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
