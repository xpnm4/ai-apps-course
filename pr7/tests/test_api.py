"""Перевірка ендпоінта на збоях і на одному нормальному рахунку.

Запуск з папки pr7:  python tests/test_api.py
Останній випадок викликає модель (один запит).
"""

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def png(w, h) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


def main() -> int:
    client = TestClient(app)
    cases = [
        ("порожній файл", {"image": ("a.png", b"", "image/png")}, 400),
        ("текстовий файл", {"image": ("a.png", "це не картинка".encode(), "image/png")}, 415),
        ("картинка 200×150", {"image": ("small.png", png(200, 150), "image/png")}, 422),
        ("без файлу", None, 400),
        ("rahunok-01.png", {"image": ("rahunok-01.png", (ROOT / "samples/clean/rahunok-01.png").read_bytes(), "image/png")}, 200),
    ]
    failed = 0
    for name, files, expected in cases:
        r = client.post("/api/extract", files=files) if files else client.post("/api/extract")
        data = r.json()
        ok = r.status_code == expected
        failed += not ok
        print(f"[{'OK' if ok else 'ПРОВАЛ'}] {name}: {r.status_code} (очікувалось {expected})")
        if r.status_code == 200:
            print(f"    рішення: {data['decision']}; причини: {data['reasons']}")
            print(f"    проблеми: {[(i['field'], i['rule'], i['severity']) for i in data['issues']]}")
            print(f"    зображення: {data['image']}; час: {data['elapsed']}; токени: {data['usage']}")
        else:
            print(f"    detail: {data.get('detail')}")
    print(f"\nПровалено: {failed} з {len(cases)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
