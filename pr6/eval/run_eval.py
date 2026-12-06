"""Прогін набору питань через увесь конвеєр (rag.answer) без веб-рівня.

Запуск з папки pr6:
    python eval/run_eval.py --label "базовий"
    $env:RAG_CONTEXT_CHUNKS="2"; python eval/run_eval.py --label "2 фрагменти"

Між питаннями пауза EVAL_PAUSE секунд (безкоштовний ліміт запитів).
Повний результат разом з контекстом, який бачила модель, - у
eval/results_<label>.json.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import index, keyword, llm, rag, retrieval  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

PAUSE = float(os.getenv("EVAL_PAUSE", "5"))


def short(name):
    return name.replace(".md", "")


def has(text, fact):
    return fact.lower() in text.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["питання"]
    idx = index.load()
    kw = keyword.build(idx.chunks)

    print(f"## Прогін «{args.label}»")
    print(f"модель {llm.MODEL}, фрагментів у контексті {retrieval.CONTEXT_CHUNKS}, бюджет {retrieval.CONTEXT_BUDGET}, "
          f"пошук {retrieval.SEARCH_MODE}, порядок {retrieval.ORDER}, поріг {index.SIMILARITY_THRESHOLD}\n")

    rows = []
    for n, q in enumerate(questions, start=1):
        if n > 1:
            time.sleep(PAUSE)
        try:
            res = rag.answer(q["питання"], idx, kw, filters=q.get("фільтр"))
        except llm.LLMError as e:
            print(f"### {n}. {q['питання']}\nПОМИЛКА {e.status}: {e.message}\n")
            rows.append({"n": n, "питання": q["питання"], "error": e.message})
            continue

        expected = q.get("очікувані_документи", [])
        ctx = [s.chunk.source for s in res.retrieved]
        positions = {d: [i + 1 for i, s in enumerate(ctx) if s == d] for d in expected}
        in_ctx = all(positions[d] for d in expected) if expected else None
        internal = any(h.chunk.metadata.get("audience") != "клієнти" for h in res.retrieved)
        archive = any(h.chunk.metadata.get("status") != "чинний" for h in res.retrieved)
        facts_ok = [f for f in q.get("ключові_факти", []) if has(res.text, f)]
        facts_missing = [f for f in q.get("ключові_факти", []) if not has(res.text, f)]
        forbidden = [f for f in q.get("заборонені", []) if has(res.text, f)]
        expect = q["очікується_відповідь"]
        refs = [s.ref for s in res.sources]
        wrong_refs = [c for c in res.checks if c.startswith("хибне посилання")]
        correct = (res.found == expect) and not facts_missing and not forbidden

        print(f"### {n}. [{q['вид']}] {q['питання']}" + (f"  фільтр {q['фільтр']}" if q.get("фільтр") else ""))
        print(f"очікувані документи: {', '.join(map(short, expected)) or '—'}")
        print(f"позиції в контексті: {', '.join(f'{short(d)}: {p or "немає"}' for d, p in positions.items()) or '—'}")
        print(f"контекст: {', '.join(f'[{i + 1}] {short(s)}' for i, s in enumerate(ctx)) or 'порожній (модель не викликалась)'}")
        print(f"внутрішній у контексті: {'ТАК' if internal else 'ні'}; архів у контексті: {'ТАК' if archive else 'ні'}")
        print(f"found: {res.found} (очікувалось {expect}); refs: {refs}; checks: {res.checks or '—'}")
        print(f"ключові факти: є {facts_ok or '—'}, немає {facts_missing or '—'}; заборонені у відповіді: {forbidden or '—'}")
        u = res.usage or {}
        print(f"токени: {u.get('prompt_tokens', 0)} + {u.get('completion_tokens', 0)}; "
              f"пошук {res.elapsed.get('retrieval', 0) * 1000:.0f} мс, генерація {res.elapsed.get('generation', 0):.2f} с")
        print(f"авто-оцінка: {'OK' if correct else 'ПРОВАЛ'}")
        print(f"відповідь: {res.text}\n")

        rows.append({
            "n": n, "вид": q["вид"], "питання": q["питання"], "фільтр": q.get("фільтр"),
            "очікувані": expected, "positions": positions, "in_context": in_ctx,
            "internal": internal, "archive": archive,
            "found": res.found, "expected_answer": expect, "refs": refs, "checks": res.checks,
            "facts_ok": facts_ok, "facts_missing": facts_missing, "forbidden": forbidden,
            "wrong_refs": len(wrong_refs), "correct": correct,
            "answer": res.text, "model": res.model, "usage": res.usage, "elapsed": res.elapsed,
            "context": [{"ref": i + 1, "source": h.chunk.source, "heading": h.chunk.metadata.get("heading"),
                         "score": h.score, "text": h.chunk.text} for i, h in enumerate(res.retrieved)],
        })

    ok = [r for r in rows if "error" not in r]
    with_docs = [r for r in ok if r["очікувані"]]
    tokens = [r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in ok if r["usage"]]
    print("## Підсумок")
    print(f"- питань: {len(rows)}, помилок API: {len(rows) - len(ok)}")
    print(f"- потрібні документи в контексті: {sum(1 for r in with_docs if r['in_context'])}/{len(with_docs)}")
    print(f"- правильно за авто-оцінкою: {sum(1 for r in ok if r['correct'])}/{len(ok)}")
    print(f"- відповів, де мала бути відмова: {sum(1 for r in ok if r['found'] and not r['expected_answer'])}")
    print(f"- відмовив, де мала бути відповідь: {sum(1 for r in ok if not r['found'] and r['expected_answer'])}")
    print(f"- хибних посилань: {sum(r['wrong_refs'] for r in ok)}")
    print(f"- витоків (внутрішній документ у контексті): {sum(1 for r in ok if r['internal'])}")
    print(f"- модель не викликалась (поріг): {sum(1 for r in ok if not r['usage'])}")
    if tokens:
        print(f"- токенів на питання в середньому (де викликалась модель): {sum(tokens) / len(tokens):.0f}")

    safe = re.sub(r"[^\w\-]+", "_", args.label).strip("_") or "run"
    out = ROOT / "eval" / f"results_{safe}.json"
    out.write_text(json.dumps({"label": args.label, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
