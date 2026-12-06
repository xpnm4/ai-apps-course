"""Прогін набору запитів обома способами без веб-рівня.

Запуск з папки pr5:
    python compare/run_compare.py
    python compare/run_compare.py --top-k 5 --label "базовий"

Що змінювати для експерименту - через змінні середовища, наприклад
(PowerShell):
    $env:KEYWORD_STEMMING="0"; python compare/run_compare.py --label "без стемінгу"
    $env:EMBEDDING_PREFIXES="0"; python ingest.py; python compare/run_compare.py --label "без префіксів"
(після експерименту з префіксами індекс треба перебудувати назад).

Час семантичного пошуку включає кодування запиту (модель прогріта заздалегідь).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings, index, keyword  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def position(hits, expected):
    """Позиція (з 1) першого фрагмента з очікуваного документа, або None."""
    for i, h in enumerate(hits, start=1):
        if h.chunk.source == expected:
            return i
    return None


def run_one(idx, kw, query, filters, top_k):
    t = time.perf_counter()
    vec = embeddings.embed_query(query)
    sem = index.search(idx, vec, top_k=top_k, filters=filters, threshold=None)
    t_sem = time.perf_counter() - t

    t = time.perf_counter()
    key = keyword.search(kw, query, top_k=top_k, filters=filters)
    t_key = time.perf_counter() - t
    return {"semantic": (sem, t_sem), "keyword": (key, t_key)}


def short(name):
    return name.replace(".md", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(ROOT / "compare" / "queries.json"))
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    data = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    queries = data["запити"]

    idx = index.load()
    if idx.model_name != embeddings.MODEL_NAME or idx.extra.get("prefixes", embeddings.USE_PREFIXES) != embeddings.USE_PREFIXES:
        print("УВАГА: індекс збудовано з іншими налаштуваннями моделі - перебудуйте його")
        return 1
    kw = keyword.build(idx.chunks)
    embeddings.embed_query("прогрів")  # щоб завантаження моделі не потрапило в час першого запиту

    print(f"## Прогін {args.label}".rstrip())
    print(f"модель {idx.model_name}, префікси {idx.extra.get('prefixes')}, "
          f"фрагмент {idx.extra.get('chunk_size')}/{idx.extra.get('chunk_overlap')}, "
          f"стемінг BM25 {keyword.STEMMING}, top-k {args.top_k}, фрагментів {len(idx)}\n")

    runs = []  # (номер, запит, фільтр)
    for n, q in enumerate(queries, start=1):
        runs.append((n, q, None))
        if q.get("фільтр"):
            runs.append((n, q, q["фільтр"]))

    print("| № | вид | фільтр | спосіб | позиція | 1-й результат (оцінка) | оцінка очікуваного | час, мс |")
    print("|---|---|---|---|---|---|---|---|")
    stats = {"semantic": [], "keyword": []}
    out_scores = []        # найкраща семантична оцінка для запитів поза колекцією
    found_scores = []      # оцінка очікуваного документа, коли він на 1-му місці
    for n, q, flt in runs:
        expected = q.get("очікуваний_документ", "")
        res = run_one(idx, kw, q["запит"], flt, args.top_k)
        for method in ("semantic", "keyword"):
            hits, sec = res[method]
            top = f"{short(hits[0].chunk.source)} ({hits[0].score:.3f})" if hits else "—"
            if expected:
                pos = position(hits, expected)
                pos_txt = str(pos) if pos else "немає"
                exp_score = f"{hits[pos - 1].score:.3f}" if pos else "—"
                if flt is None:
                    stats[method].append(pos)
                if method == "semantic" and pos == 1 and flt is None:
                    found_scores.append((hits[0].score, n))
            else:
                internal = any(h.chunk.metadata.get("audience") == "персонал" for h in hits)
                pos_txt = "внутр. є!" if internal else "відп. немає"
                exp_score = "—"
                if method == "semantic" and q.get("вид") == "поза колекцією" and hits:
                    out_scores.append((hits[0].score, n))
            flt_txt = ", ".join(f"{k}={v}" for k, v in flt.items()) if flt else ""
            print(f"| {n} | {q.get('вид', '')} | {flt_txt} | {method} | {pos_txt} | {top} | {exp_score} | {sec * 1000:.1f} |")

    print("\n### Підсумок (без фільтрів, тільки запити з очікуваним документом)")
    for method, poss in stats.items():
        total = len(poss)
        h1 = sum(1 for p in poss if p == 1)
        h3 = sum(1 for p in poss if p and p <= 3)
        print(f"- {method}: hit@1 = {h1}/{total}, hit@3 = {h3}/{total}")

    print("\n### Для порога (семантичний)")
    if found_scores:
        found_scores.sort()
        print("оцінки знайдених на 1-му місці: " + ", ".join(f"{s:.3f} (№{n})" for s, n in found_scores))
    if out_scores:
        print("найкраща оцінка для запитів поза колекцією: " + ", ".join(f"{s:.3f} (№{n})" for s, n in out_scores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
