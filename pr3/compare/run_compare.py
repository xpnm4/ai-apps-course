"""Прогін набору звернень з requests.json при заданій температурі.

Запуск з папки pr3:
    python compare/run_compare.py 0.2
    python compare/run_compare.py 1.5

Кожне звернення проганяється двічі, щоб побачити, чи повторюється відповідь.
Результат зберігається в compare/results_t<температура>.json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import llm  # noqa: E402

HERE = Path(__file__).parent
REPEATS = 2
PAUSE = 7  # секунд між запитами, щоб не впиратися в ліміт безкоштовного рівня


def main():
    temperature = float(sys.argv[1]) if len(sys.argv) > 1 else llm.TEMPERATURE
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))["звернення"]
    context = (HERE.parent / "context.md").read_text(encoding="utf-8")

    results = []
    for req in requests:
        print(f"\n[{req['вид']}] {req['текст']}")
        runs = []
        for i in range(REPEATS):
            try:
                r = llm.ask(req["текст"], context, temperature)
                print(f"  #{i + 1} ({r['elapsed']} с, {r['tokens']['completion']} ток.): {r['answer']}")
                runs.append(r)
            except llm.LLMError as e:
                print(f"  #{i + 1} помилка {e.status}: {e.message}")
                runs.append({"error": e.status, "message": e.message})
            time.sleep(PAUSE)
        results.append({"вид": req["вид"], "текст": req["текст"], "відповіді": runs})

    out = HERE / f"results_t{temperature}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено в {out}")


if __name__ == "__main__":
    main()
