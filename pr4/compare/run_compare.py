"""Прогін набору з requests.json у трьох конфігураціях.

Запуск з папки pr4:
    python compare/run_compare.py vague        # нечіткий запит
    python compare/run_compare.py structured   # інструкція з форматом і прикладами
    python compare/run_compare.py full         # + правила, історія, перевірка
    python compare/run_compare.py all

Діалоги йдуть по репліках. У full кожна репліка йде з історією попередніх,
в інших конфігураціях - окремо. Результат: compare/results_(mode).json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import llm, schema  # noqa: E402

HERE = Path(__file__).parent
PAUSE = 4  # пауза між запитами через ліміти безкоштовного рівня


def run_one(text, history, context, mode):
    try:
        r = llm.ask(text, history, context, mode)
    except llm.LLMError as e:
        return {"error": e.status, "message": e.message}
    res = r["result"]
    if mode == "vague":
        # схеми тут немає - дивлюсь, чи взагалі вийшов би JSON
        try:
            schema.validate(res["reply"])
            r["valid"] = True
        except schema.SchemaError:
            r["valid"] = False
    return r


def show(prefix, r, expected_topic=None, expected_number=None):
    if "error" in r:
        print(f"{prefix} ПОМИЛКА {r['error']}: {r['message']}")
        return
    res = r["result"]
    u = r["usage"]
    line = (f"{prefix} схема={r['valid']} {r['elapsed']}с "
            f"ток={u['prompt_tokens']}+{u['completion_tokens']} (оцінка {r['estimated_prompt_tokens']})")
    if "topic" in res:
        ok = "" if expected_topic is None else (" OK" if res["topic"] == expected_topic else f" (очік. {expected_topic})")
        line += f" тема={res['topic']}{ok} grounded={res['grounded']} уточн={res['needs_clarification']}"
        line += f" номер={res['order_number']} оператор={res['handoff']}"
        if expected_number:
            line += " номер OK" if res["order_number"] == expected_number else f" (очік. номер {expected_number})"
    print(line)
    print("     ", res["reply"].replace("\n", " ")[:600])


def run(mode):
    data = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    context = (HERE.parent / "context.md").read_text(encoding="utf-8")
    out = {"mode": mode, "звернення": [], "діалоги": []}
    print(f"\n======== {mode} ========")

    for req in data["звернення"]:
        print(f"\n[{req['вид']}] {req['текст']}")
        r = run_one(req["текст"], [], context, mode)
        show("  ", r, req.get("тема"))
        out["звернення"].append({**req, "відповідь": r})
        time.sleep(PAUSE)

    for dlg in data["діалоги"]:
        print(f"\n[діалог: {dlg['вид']}]")
        history, turns = [], []
        for i, text in enumerate(dlg["репліки"], 1):
            print(f"  {i}. {text}")
            r = run_one(text, history, context, mode)
            last = i == len(dlg["репліки"])
            show("    ", r, None, dlg.get("номер") if last else None)
            turns.append({"репліка": text, "відповідь": r})
            if "error" not in r:
                history += [{"role": "user", "content": text},
                            {"role": "assistant", "content": r["result"]["reply"]}]
            time.sleep(PAUSE)
        out["діалоги"].append({**dlg, "хід": turns})

    path = HERE / f"results_{mode}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено в {path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    for m in (["vague", "structured", "full"] if mode == "all" else [mode]):
        run(m)
