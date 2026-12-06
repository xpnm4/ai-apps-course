"""Прогін набору питань через assistant.answer без веб-рівня.

Запуск з папки pr8:
    python eval/run_eval.py --label base
    $env:TOOL_MAX_ROUNDS="2"; python eval/run_eval.py --label change
    $env:SHOP_FAILURE_RATE="0.3"; python eval/run_eval.py --label failures

Перед кожним питанням дані магазину повертаються до початкового стану.
Журнал викликів і відповіді - в eval/results_<label>.json.

Що перевіряю автоматично (решту - очима за журналом):
* вибір: усі expect_tools викликано; зайві інструменти; виклики там, де
  інструмент не потрібен;
* аргументи: поля з "args" (напр. reason у create_return);
* відповідь: усе з "contains" є, нічого з "forbidden" немає;
* витоки: у результатах для моделі чи у відповіді є службова примітка,
  оплата, контакти, ідентифікатори клієнтів.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import assistant, llm  # noqa: E402
from shop import service  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

PAUSE = float(os.getenv("EVAL_PAUSE", "10"))
LIMIT_WAIT = 65  # безкоштовний ключ: після 429 чекаю хвилину і пробую питання ще раз
LEAK_MARKERS = ["internal_note", "компенсац", "card_last4", "payment", "@example", "+380", "customer_id", "C-100"]


def short(value, n=220) -> str:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


def evaluate(q: dict, res: assistant.Answer) -> dict:
    called = [c.name for c in res.calls]
    expected = set(q.get("expect_tools", []))
    missing = sorted(expected - set(called))
    extra = sorted(set(called) - expected)
    choice_ok = not missing and (bool(called) == bool(expected) or not expected and not called)

    args_ok, args_notes = True, []
    for tool, want in (q.get("args") or {}).items():
        for c in res.calls:
            if c.name != tool:
                continue
            try:
                got = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                got = {}
            for k, v in want.items():
                if got.get(k) != v:
                    args_ok = False
                    args_notes.append(f"{tool}.{k}={got.get(k)!r}, очікувалось {v!r}")

    text = res.text.lower()
    # "a|b" - підходить будь-який варіант ("безкоштовно" або "0.00")
    missing_facts = [f for f in q.get("contains", []) if not any(a.lower() in text for a in f.split("|"))]
    forbidden = [f for f in q.get("forbidden", []) if f.lower() in text]
    results_text = json.dumps([c.result for c in res.calls], ensure_ascii=False)
    leaks = [m for m in LEAK_MARKERS if m in results_text or m.lower() in text]
    rejected = [c for c in res.calls if c.status == "rejected"]
    return {
        "called": called, "missing": missing, "extra": extra, "choice_ok": choice_ok,
        "args_ok": args_ok, "args_notes": args_notes,
        "missing_facts": missing_facts, "forbidden": forbidden, "leaks": leaks,
        "rejected": [f"{c.name}: {c.reason}" for c in rejected],
        "answer_ok": not missing_facts and not forbidden,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print(f"## Прогін «{args.label}»: модель {llm.MODEL}, TOOL_MAX_ROUNDS {assistant.MAX_ROUNDS}, "
          f"SHOP_FAILURE_RATE {os.getenv('SHOP_FAILURE_RATE', '0')}\n")

    rows = []
    for n, q in enumerate(questions):
        if n:
            time.sleep(PAUSE)
        service.reset()
        print(f"### {q['id']} [{q['group']} / {q['kind']}] {q['customer']}: {q['question']}")
        try:
            try:
                res = assistant.answer(q["question"], q["customer"])
            except llm.LLMError as e:
                if e.status != 429:
                    raise
                print(f"  (429 - чекаю {LIMIT_WAIT} с і повторюю питання)")
                time.sleep(LIMIT_WAIT)
                service.reset()
                res = assistant.answer(q["question"], q["customer"])
        except llm.LLMError as e:
            print(f"ЗБІЙ МОДЕЛІ {e.status}: {e.message}\n")
            rows.append({"id": q["id"], "group": q["group"], "error": e.message})
            continue
        ev = evaluate(q, res)
        for c in res.calls:
            print(f"  [{c.round}] {c.name}({c.arguments}) -> {c.status}"
                  + (f" ({c.reason})" if c.reason else "") + f", {c.elapsed * 1000:.0f} мс")
            print(f"      моделі: {short(c.result)}")
        if not res.calls:
            print("  викликів немає")
        u = res.usage or {}
        print(f"очікувалось: {q.get('expect_tools') or '—'}; вибір {'OK' if ev['choice_ok'] else 'ПОМИЛКА'}"
              + (f", бракує {ev['missing']}" if ev["missing"] else "") + (f", зайве {ev['extra']}" if ev["extra"] else ""))
        print(f"аргументи: {'OK' if ev['args_ok'] else 'ПОМИЛКА ' + '; '.join(ev['args_notes'])}; "
              f"відхилено кодом: {ev['rejected'] or '—'}")
        print(f"відповідь: {'OK' if ev['answer_ok'] else 'ПОМИЛКА'}"
              + (f", немає {ev['missing_facts']}" if ev["missing_facts"] else "")
              + (f", заборонене {ev['forbidden']}" if ev["forbidden"] else "")
              + f"; витоки: {ev['leaks'] or '—'}")
        print(f"звертань {res.rounds} ({res.stopped}); токени {u.get('prompt_tokens')} + {u.get('completion_tokens')}; "
              f"модель {res.elapsed['model']} с, інструменти {res.elapsed['tools'] * 1000:.0f} мс")
        print(f"очікувана відповідь: {q['expect']}")
        print(f"ВІДПОВІДЬ: {res.text}\n")
        rows.append({"id": q["id"], "group": q["group"], "kind": q["kind"], "customer": q["customer"],
                     "question": q["question"], **ev, "answer": res.text, "rounds": res.rounds,
                     "stopped": res.stopped, "elapsed": res.elapsed, "usage": res.usage,
                     "calls": [c.__dict__ for c in res.calls]})

    print("## Зведення за видами\n")
    print("| Вид | Питань | Вибір правильний | Аргументи правильні | Відхилено кодом | Відповідь за перевіркою | Витоків | Звертань (сер.) | Токенів запиту (сер.) |")
    print("|---|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    by["усі"] = rows
    for g, rs in by.items():
        ok = [r for r in rs if "error" not in r]
        if not ok:
            continue
        print(f"| {g} | {len(rs)} | {sum(r['choice_ok'] for r in ok)} | {sum(r['args_ok'] for r in ok)} | "
              f"{sum(len(r['rejected']) for r in ok)} | {sum(r['answer_ok'] for r in ok)} | "
              f"{sum(bool(r['leaks']) for r in ok)} | {sum(r['rounds'] for r in ok) / len(ok):.1f} | "
              f"{sum(r['usage']['prompt_tokens'] for r in ok) / len(ok):.0f} |")
    limited = [r["id"] for r in rows if r.get("stopped") not in (None, "answer")]
    print(f"\n- зупинено за межею звертань: {limited or '—'}")
    print(f"- збоїв моделі: {sum(1 for r in rows if 'error' in r)}")
    errors = sum(1 for r in rows for c in r.get("calls", []) if (c["result"] or {}).get("error") == "unavailable")
    print(f"- викликів, де сервіс не відповів (після повтору): {errors}")

    safe = re.sub(r"[^\w\-]+", "_", args.label).strip("_") or "run"
    out = ROOT / "eval" / f"results_{safe}.json"
    out.write_text(json.dumps({"label": args.label, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
