"""Окремі перевірки: перезапуск, подвійне підтвердження, повторне звернення,
межі часу й токенів, помилки запиту.

Запуск з папки pr9:  python eval/checks.py

Перезапуск - справжній: застосунок запускається окремим процесом uvicorn,
зупиняється і запускається знову. Стан звернень - у eval/runs_checks.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

PORT = 8019
URL = f"http://127.0.0.1:{PORT}"
RUNS = ROOT / "eval" / "runs_checks"
REQS = {r["id"]: r for r in json.loads((ROOT / "eval/requests.json").read_text(encoding="utf-8"))}


def server():
    env = {**os.environ, "RUNS_DIR": str(RUNS), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)],
                            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            httpx.get(URL + "/api/customers", timeout=1)
            return proc
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("застосунок не запустився")


def stop(proc):
    proc.terminate()
    proc.wait(timeout=10)


def send(req_id):
    r = REQS[req_id]
    return httpx.post(URL + "/api/requests", json={"customer_id": r["customer"], "text": r["text"], "mode": "workflow"},
                      timeout=120)


def show(title, run):
    print(f"  {title}: {run['status']}; кроки: {' → '.join(s['name'] + ':' + s['status'] for s in run['steps'])}")
    if run.get("stopped"):
        print(f"    причина: {run['stopped']}")
    print(f"    відповідь: {run['reply']}")


def restart_checks():
    print("## Перезапуск, подвійне підтвердження, повторне звернення\n")
    shutil.rmtree(RUNS, ignore_errors=True)
    proc = server()
    first = send("r01").json()
    show("r01 до перезапуску", first)
    stop(proc)
    print("  застосунок зупинено й запущено знову")
    proc = server()
    try:
        queue = httpx.get(URL + "/api/runs", params={"status": "awaiting_approval"}).json()
        print(f"  у черзі після перезапуску: {[q['run_id'] for q in queue]} (чекали {first['run_id']})")

        codes = []

        def approve():
            r = httpx.post(f"{URL}/api/runs/{first['run_id']}/decision", json={"approve": True}, timeout=120)
            codes.append((r.status_code, r.json().get("status") or r.json().get("detail")))

        threads = [threading.Thread(target=approve) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print(f"  два підтвердження одночасно: {codes}")
        r = httpx.post(f"{URL}/api/runs/{first['run_id']}/decision", json={"approve": True}, timeout=120)
        print(f"  третє підтвердження пізніше: {r.status_code} {r.json().get('detail')}")
        run = httpx.get(f"{URL}/api/runs/{first['run_id']}").json()
        created = [s for s in run["steps"] if s["name"] == "create_return"]
        print(f"  кроків create_return у журналі: {len(created)}; результат: {run['data'].get('result', {}).get('return_id')}"
              if "data" in run else f"  кроків create_return у журналі: {len(created)}")
        show("r01 після підтвердження", run)

        again = send("r16").json()
        show("r16 одразу після r01", again)
    finally:
        stop(proc)
    proc = server()
    try:
        again = send("r16").json()
        show("r16 після ще одного перезапуску (магазин «забув» заявку)", again)
        print(f"\n  404 на невідоме звернення: {httpx.get(URL + '/api/runs/W-nope').status_code}; "
              f"рішення по невідомому: {httpx.post(URL + '/api/runs/W-nope/decision', json={'approve': True}).status_code}")
        bad = httpx.post(URL + "/api/requests", json={"customer_id": "C-1001", "text": "  ", "mode": "workflow"})
        who = httpx.post(URL + "/api/requests", json={"customer_id": "C-9999", "text": "Де 10458?", "mode": "workflow"})
        print(f"  порожній текст: {bad.status_code} {bad.json()['detail']}; невідомий клієнт: {who.status_code} "
              f"{who.json()['detail']}")
    finally:
        stop(proc)


def limit_checks():
    from app import store, workflow
    from shop import service

    print("\n## Межі\n")
    cases = [
        ("WORKFLOW_TIMEOUT=3 і SHOP_DELAY_MS=1500, r01", {"TIMEOUT": 3}, {"SHOP_DELAY_MS": "1500"}, "r01"),
        ("WORKFLOW_TIMEOUT=3 і SHOP_DELAY_MS=1500, r07", {"TIMEOUT": 3}, {"SHOP_DELAY_MS": "1500"}, "r07"),
        ("WORKFLOW_TOKEN_BUDGET=1000, r01", {"TOKEN_BUDGET": 1000}, {}, "r01"),
        ("WORKFLOW_TOKEN_BUDGET=1000, r07", {"TOKEN_BUDGET": 1000}, {}, "r07"),
        ("WORKFLOW_TOKEN_BUDGET=700, r02", {"TOKEN_BUDGET": 700}, {}, "r02"),
        ("WORKFLOW_MAX_STEPS=8, r01", {"MAX_STEPS": 8}, {}, "r01"),
    ]
    saved = {k: getattr(workflow, k) for k in ("TIMEOUT", "TOKEN_BUDGET", "MAX_STEPS")}
    for n, (title, consts, env, rid) in enumerate(cases):
        time.sleep(4)
        service.reset()
        store.RUNS_DIR = RUNS / "limits" / str(n)  # окремо, щоб попередній випадок не був «повтором»
        for k, v in consts.items():
            setattr(workflow, k, v)
        os.environ.update(env)
        try:
            run = workflow.start(REQS[rid]["text"], REQS[rid]["customer"])
            if run.status == workflow.WAITING:
                run = workflow.resume(run.run_id, True)
        finally:
            for k, v in saved.items():
                setattr(workflow, k, v)
            for k in env:
                os.environ.pop(k, None)
        print(f"### {title}")
        show("результат", store.to_dict(run))
        print(f"    токенів {run.usage}, час {run.elapsed}; заявок у магазині: {len(service.list_returns())}\n")


if __name__ == "__main__":
    which = sys.argv[1:] or ["restart", "limits"]
    if "restart" in which:
        restart_checks()
    if "limits" in which:
        limit_checks()
