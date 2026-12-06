"""Прогін зразків через конвеєр (extraction.process) без веб-рівня і
порівняння з правильними значеннями поле за полем.

Запуск з папки pr7:
    python eval/run_eval.py --label 1600
    $env:IMAGE_MAX_SIDE="800"; python eval/run_eval.py --label 800
    python eval/run_eval.py --label 1600 --resume       # доробити ті, що впали (429)
    python eval/run_eval.py --label 1600 --report-only  # тільки звіт зі збереженого

Зразки: samples/expected.json + samples/own/expected.json (якщо є).
Усе, включно із сирою відповіддю моделі, - в eval/results_<label>.json.

Мітки полів: ok - правильно, error - помилка, miss - пропуск (null),
invent - вигадка (очікувався null). Порівнюю після нормалізації (app/normalize.py):
дати й суми - як дати й числа, IBAN і коди - без пробілів, номер - без
пробілів і регістру, назви - без лапок, регістру і різниці в апострофах.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import extraction, images, llm, normalize  # noqa: E402
from app.rules import get  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

PAUSE = float(os.getenv("EVAL_PAUSE", "4"))
SAMPLES = ROOT / "samples"
VARIANTS = ["clean", "blur", "lowres", "jpeg", "faded", "photo", "crop", "own"]
CRITICAL = ["supplier.iban", "supplier.code", "total"]
MONEY = {"price", "amount", "total_without_vat", "vat", "total"}
LABELS = {"ok": "правильно", "error": "помилка", "miss": "пропуск", "invent": "вигадка"}


def load_samples() -> dict:
    samples = json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))
    own = SAMPLES / "own" / "expected.json"
    if own.exists():
        for k, v in json.loads(own.read_text(encoding="utf-8")).items():
            samples[k] = dict(v, variant="own")
    return samples


def flatten(fields: dict) -> dict:
    """{'supplier': {'iban': ...}, 'items': [...]} -> {'supplier.iban': ..., 'items.0.amount': ...}"""
    out = {}
    for k, v in fields.items():
        if k == "unreadable":
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{k}.{kk}"] = vv
        elif isinstance(v, list):
            for i, row in enumerate(v):
                for kk, vv in (row or {}).items():
                    out[f"{k}.{i}.{kk}"] = vv
        else:
            out[k] = v
    return out


def same(path: str, expected, got) -> bool:
    last = path.split(".")[-1]
    try:
        if path == "document_type":
            g = str(got).lower()
            if expected == "рахунок":
                return "рахунок" in g and "накладн" not in g
            return "накладн" in g if "накладн" in expected else normalize.name(expected) == normalize.name(got)
        if last in ("date", "valid_until"):
            return normalize.parse_date(expected) == normalize.parse_date(got)
        if path == "vat":
            return normalize.vat(expected) == normalize.vat(got)
        if last in MONEY or last == "quantity":
            return normalize.money(expected) == normalize.money(got)
        if last == "iban":
            return normalize.iban(expected) == normalize.iban(got)
        if last == "code":
            return normalize.code(expected) == normalize.code(got)
        if last == "number":
            return re.sub(r"\s", "", str(expected)).lower() == re.sub(r"\s", "", str(got)).lower()
        if last == "unit":
            return normalize.name(expected).rstrip(".") == normalize.name(got).rstrip(".")
        return normalize.name(expected) == normalize.name(got)
    except normalize.FormatError:
        return False


def compare(expected: dict, document: dict) -> dict:
    exp, got = flatten(expected), flatten(document or {})
    marks = {}
    for path in list(exp) + [p for p in got if p not in exp]:
        e, g = exp.get(path), got.get(path)
        g_empty = g is None or (isinstance(g, str) and not g.strip())
        if e is None:
            marks[path] = "ok" if g_empty else "invent"
        elif g_empty:
            marks[path] = "miss"
        else:
            marks[path] = "ok" if same(path, e, g) else "error"
    return marks


def caught(path: str, issues: list[dict]) -> bool:
    last = path.split(".")[-1]
    for i in issues:
        if i["severity"] != "error":
            continue
        f = i["field"]
        if f == path or path.startswith(f + ".") or f.startswith(path + "."):
            return True
        if (last in MONEY or last == "quantity") and i["rule"].startswith("arithmetic"):
            return True
    return False


def run(samples: dict, label: str, resume: bool) -> dict:
    out = ROOT / "eval" / f"results_{label}.json"
    rows = {}
    if resume and out.exists():
        rows = {r["file"]: r for r in json.loads(out.read_text(encoding="utf-8"))["rows"] if "error" not in r}
        print(f"Продовжую: уже є {len(rows)} результатів без помилок\n")
    first = True
    for name in samples:
        if name in rows:
            continue
        if not first:
            time.sleep(PAUSE)
        first = False
        print(f"... {name}", flush=True)
        row = {"file": name}
        try:
            res = extraction.process((SAMPLES / name).read_bytes())
            row.update(decision=res.decision, reasons=res.reasons, document=res.document,
                       issues=[i.__dict__ for i in res.issues], image=res.image, model=res.model,
                       elapsed=res.elapsed, usage=res.usage, raw=res.raw)
        except (llm.LLMError, images.ImageError) as e:
            row.update(error=e.message, status=e.status, raw=getattr(e, "raw", None))
            print(f"    ПОМИЛКА {e.status}: {e.message}")
        rows[name] = row
        out.write_text(json.dumps({"label": label, "settings": settings(), "rows": list(rows.values())},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    return {"label": label, "settings": settings(), "rows": [rows[n] for n in samples if n in rows]}


def settings() -> dict:
    return {"model": llm.MODEL, "IMAGE_MAX_SIDE": images.IMAGE_MAX_SIDE, "IMAGE_FORMAT": images.IMAGE_FORMAT,
            "response_format": llm.RESPONSE_FORMAT}


def report(samples: dict, data: dict) -> None:
    s = data.get("settings", {})
    print(f"\n## Прогін «{data['label']}»: модель {s.get('model')}, IMAGE_MAX_SIDE {s.get('IMAGE_MAX_SIDE')}, "
          f"формат {s.get('IMAGE_FORMAT')}, response_format {s.get('response_format')}\n")

    per_variant = defaultdict(Counter)
    critical = defaultdict(Counter)
    tokens, times = defaultdict(list), defaultdict(list)
    matrix = Counter()
    silent_total = 0

    for row in data["rows"]:
        name = row["file"]
        sample = samples[name]
        variant = sample["variant"]
        v = per_variant[variant]
        v["files"] += 1
        exp_dec = sample["expected_decision"]
        print(f"### {name} [{variant}]")
        if "error" in row:
            print(f"ПОМИЛКА {row['status']}: {row['error']}\n")
            matrix[(exp_dec, "помилка")] += 1
            v["api_errors"] += 1
            continue

        decision, issues = row["decision"], row["issues"]
        marks = compare(sample["fields"], row["document"])
        fired = sorted({i["rule"] for i in issues if i["severity"] == "error"})
        warns = sorted({i["rule"] for i in issues if i["severity"] == "warning"})
        u = row.get("usage") or {}
        tokens[variant].append(u.get("prompt_tokens", 0))
        times[variant].append(row["elapsed"].get("extraction", 0))
        matrix[(exp_dec, decision)] += 1
        v["decision_ok"] += decision == exp_dec

        print(f"рішення: {decision} (очікувалось {exp_dec}){'' if decision == exp_dec else '  <-- НЕ ЗБІГЛОСЬ'}")
        print(f"правила: {fired or '—'}; очікувались: {sample['expected_checks'] or '—'}; попередження: {warns or '—'}")
        unreadable = (row["document"] or {}).get("unreadable") or []
        print(f"unreadable: {unreadable or '—'}; різкість {row['image'].get('sharpness')}; "
              f"надіслано {row['image']['sent']['width']}×{row['image']['sent']['height']}")
        print(f"токени: {u.get('prompt_tokens')} + {u.get('completion_tokens')}; вилучення {row['elapsed'].get('extraction')} с")

        exp_flat, got_flat = flatten(sample["fields"]), flatten(row["document"] or {})
        silent_here = 0
        for path, m in marks.items():
            v[m] += 1
            if path in CRITICAL:
                critical[variant][m] += 1
            if m == "ok":
                continue
            line = f"  {path}: {LABELS[m]} — вилучено {got_flat.get(path)!r}, правильно {exp_flat.get(path)!r}"
            if m in ("error", "invent"):
                if caught(path, issues):
                    v["caught"] += 1
                    line += " (спіймано правилом)"
                else:
                    line += " НЕ СПІЙМАНО"
                if decision == "auto":
                    v["silent"] += 1
                    silent_here += 1
                    line += " ТИХА"
            print(line)
        silent_total += silent_here
        n_ok = sum(1 for m in marks.values() if m == "ok")
        print(f"полів правильно {n_ok}/{len(marks)}\n")

    print("## По варіантах\n")
    print("| Варіант | Файлів | Полів правильно | Помилок | Пропусків | Вигадок | Спіймано | Тихих | Рішення збіглося | Токени запиту (сер.) | Час, с (сер.) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in VARIANTS + sorted(set(per_variant) - set(VARIANTS)):
        if name not in per_variant:
            continue
        v = per_variant[name]
        total = v["ok"] + v["error"] + v["miss"] + v["invent"]
        tk, tm = tokens[name], times[name]
        print(f"| {name} | {v['files']} | {v['ok']}/{total} | {v['error']} | {v['miss']} | {v['invent']} | "
              f"{v['caught']}/{v['error'] + v['invent']} | {v['silent']} | {v['decision_ok']}/{v['files'] - v['api_errors']} | "
              f"{sum(tk) / len(tk) if tk else 0:.0f} | {sum(tm) / len(tm) if tm else 0:.1f} |")

    print("\n## Критичні поля (supplier.iban, supplier.code, total)\n")
    print("| Варіант | Правильно | Помилок | Пропусків | Вигадок |")
    print("|---|---|---|---|---|")
    for name in VARIANTS:
        if name in critical:
            c = critical[name]
            print(f"| {name} | {c['ok']}/{sum(c.values())} | {c['error']} | {c['miss']} | {c['invent']} |")

    print("\n## Матриця рішень (рядок - очікувалось, стовпець - вийшло)\n")
    cols = ["auto", "review", "reject", "помилка"]
    print("| | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for exp in ["auto", "review", "reject"]:
        print(f"| {exp} | " + " | ".join(str(matrix[(exp, c)]) for c in cols) + " |")

    extra = matrix[("auto", "review")] + matrix[("auto", "reject")]
    missed = matrix[("review", "auto")] + matrix[("reject", "auto")]
    print(f"\n- зайва робота людині (очікувалось auto, пішло на review/reject): {extra}")
    print(f"- пропущена проблема (очікувалось review/reject, пішло на auto): {missed}")
    print(f"- тихих помилок усього (помилка або вигадка в документі з рішенням auto): {silent_total}")
    print(f"- помилок API: {sum(1 for r in data['rows'] if 'error' in r)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    samples = load_samples()
    label = re.sub(r"[^\w\-]+", "_", args.label).strip("_") or "run"
    if args.report_only:
        data = json.loads((ROOT / "eval" / f"results_{label}.json").read_text(encoding="utf-8"))
    else:
        data = run(samples, label, args.resume)
    report(samples, data)
    print(f"\nРезультати: eval/results_{label}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
