"""Прогін детектора по зображеннях з expected.json.

Запуск з папки ПР 2:
    python eval/run_eval.py
    python eval/run_eval.py 0.5      (інший поріг)
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import detector  # noqa: E402

EVAL_DIR = Path(__file__).parent


def main():
    conf = float(sys.argv[1]) if len(sys.argv) > 1 else detector.DEFAULT_CONFIDENCE
    data = json.loads((EVAL_DIR / "expected.json").read_text(encoding="utf-8"))
    print(f"Поріг: {conf}\n")

    for item in data["images"]:
        image_bytes = (EVAL_DIR / item["file"]).read_bytes()
        res = detector.detect(image_bytes, conf)
        got = Counter(o["class"] for o in res["objects"])
        exp = Counter(item["expected"])

        missed = exp - got   # є, але не знайшов
        extra = got - exp    # знайшов зайве
        print(f"{item['file']}  ({res['inference_ms']} мс)")
        print("  очікувалось:", dict(exp) or "нічого")
        print("  знайдено:   ", dict(got) or "нічого")
        if missed:
            print("  не знайдено:", dict(missed))
        if extra:
            print("  зайве:      ", dict(extra))
        if not missed and not extra:
            print("  збігається")
        for o in res["objects"]:
            print(f"     {o['class']:<14} {o['confidence']:.2f}")
        print()


if __name__ == "__main__":
    main()
