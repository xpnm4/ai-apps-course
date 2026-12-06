"""Сценарії стійкості з eval/README.md.

Запуск з папки pr10:  python eval/run_scenarios.py [номери сценаріїв]

Кожен сценарій запускає застосунок окремим процесом uvicorn (без
--reload) зі своїми налаштуваннями поверх .env, замовляє чернетки через
API і читає потік подій так само, як сторінка. Журнал застосунку
кожного сценарію — eval/logs/sNN.log, вивід — у консоль і
eval/results_scenarios.txt.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "eval" / "logs"
PORT = 8031
URL = f"http://127.0.0.1:{PORT}"
OUT = ROOT / "eval" / "results_scenarios.txt"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

_out = []

# Звичайні налаштування сценаріїв на підставному провайдері.
MOCK = {"LLM_PROVIDER": "mock", "LLM_FALLBACK": "none", "MOCK_FAILURE_RATE": "0",
        "MOCK_FIRST_DELAY_MS": "600", "MOCK_DELAY_MS": "40"}


def say(text=""):
    print(text, flush=True)
    _out.append(text)


class Server:
    def __init__(self, name, env):
        self.name, self.env = name, env

    def __enter__(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log = open(LOGS / f"{self.name}.log", "w", encoding="utf-8")
        env = {**os.environ, **self.env, "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)],
                                     cwd=ROOT, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(80):
            try:
                httpx.get(URL + "/api/health", timeout=1)
                return self
            except httpx.HTTPError:
                time.sleep(0.25)
        raise RuntimeError("застосунок не запустився")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.log.close()

    def log_lines(self, *needles):
        text = (LOGS / f"{self.name}.log").read_text(encoding="utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if "pr10." in ln]
        if needles:
            lines = [ln for ln in lines if any(n in ln for n in needles)]
        return lines


def settings(env):
    shown = {k: v for k, v in env.items() if k != "LLM_API_KEY"}
    if "LLM_API_KEY" in env:
        shown["LLM_API_KEY"] = "порожній" if not env["LLM_API_KEY"] else "невірний (тестовий)"
    return ", ".join(f"{k}={v}" for k, v in shown.items())


def create(request_id="d01", client="eval"):
    return httpx.post(URL + "/api/drafts", json={"request_id": request_id, "client": client}, timeout=10)


def follow(draft_id, t0, since=0, stop_after=None, on_event=None):
    """Читати потік подій, як сторінка. Повертає список (t, event, data)."""
    events = []
    headers = {"Last-Event-ID": str(since)} if since else {}
    with httpx.stream("GET", f"{URL}/api/drafts/{draft_id}/events", headers=headers, timeout=120) as r:
        name, data = None, None
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
            elif line == "" and name:
                events.append((time.monotonic() - t0, name, data))
                if on_event:
                    on_event(name, data)
                name, data = None, None
                if stop_after and stop_after(events):
                    break
    return events


def path(events):
    """Стисло: події з часом, підряд ідучі delta — одним рядком."""
    parts, i = [], 0
    while i < len(events):
        t, name, data = events[i]
        if name == "delta":
            j = i
            while j + 1 < len(events) and events[j + 1][1] == "delta":
                j += 1
            parts.append(f"{t:5.2f} delta×{j - i + 1} (до {events[j][0]:.2f})")
            i = j + 1
            continue
        if name == "status":
            bits = [data.get("status", "")]
            if data.get("attempt"):
                bits.append(f"спроба {data['attempt']}/{data.get('max_attempts', '?')}")
            if data.get("provider"):
                bits.append(data["provider"] + (" запасний" if data.get("fallback") else ""))
            if data.get("pause") is not None:
                bits.append(f"пауза {data['pause']} с")
            if data.get("reset"):
                bits.append("RESET тексту")
            if data.get("detail"):
                bits.append(f"«{data['detail']}»")
            parts.append(f"{t:5.2f} status " + ", ".join(bits))
        elif name == "done":
            parts.append(f"{t:5.2f} done: {data['provider']}/{data['model']}, спроб {data['attempts']}, "
                         f"запасний {data['fallback']}, elapsed {data['elapsed']}, usage {data['usage']}, "
                         f"попередження {data['warnings']}")
        elif name == "error":
            parts.append(f"{t:5.2f} error {data}")
        else:
            parts.append(f"{t:5.2f} {name} {data}")
        i += 1
    return parts


def first_delta(events):
    return next((t for t, n, _ in events if n == "delta"), None)


def one(request_id="d01", client="eval", show=True):
    t0 = time.monotonic()
    r = create(request_id, client)
    accepted = time.monotonic() - t0
    if r.status_code != 202:
        say(f"  POST → {r.status_code} {r.text}")
        return None, []
    draft = r.json()
    events = follow(draft["draft_id"], t0)
    if show:
        say(f"  POST /api/drafts → 202 за {accepted * 1000:.0f} мс, статус {draft['status']}, чернетка {draft['draft_id']}")
        for line in path(events):
            say("    " + line)
    return draft["draft_id"], events


def snapshot(draft_id):
    return httpx.get(f"{URL}/api/drafts/{draft_id}").json()


def head(n, title, env):
    say(f"\n## {n}. {title}\n")
    say(f"Налаштування: {settings(env)}")


def show_log(server, *needles, limit=40):
    lines = server.log_lines(*needles)
    say("  журнал застосунку:")
    for ln in lines[:limit]:
        say("    " + ln.split(" ", 2)[-1] if ln[:4].isdigit() else "    " + ln)


# ----------------------------------------------------------------- сценарії

def s01():
    env = dict(MOCK)
    head(1, "Звичайна чернетка", env)
    with Server("s01", env) as srv:
        draft_id, events = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, attempts={snap['attempts']}, elapsed={snap['elapsed']}, "
            f"подій {snap['events']}")
        say(f"  кнопки (як на сторінці): queued/running — «Скасувати» активна, «Скласти» і «Повторити» ні; "
            f"після done — навпаки")
        show_log(srv)


def s02():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "timeout", "LLM_TIMEOUT": "3",
           "LLM_MAX_ATTEMPTS": "2"}
    head(2, "Таймаут спроби", env)
    with Server("s02", env) as srv:
        one("d01")
        show_log(srv)


def s03():
    env = {**MOCK, "MOCK_DELAY_MS": "3000", "LLM_IDLE_TIMEOUT": "2", "LLM_MAX_ATTEMPTS": "2"}
    head(3, "Таймаут бездіяльності", env)
    with Server("s03", env) as srv:
        draft_id, _ = one("d01")
        snap = snapshot(draft_id)
        say(f"  у знімку лишився текст: «{snap['text']}» (status {snap['status']})")
        show_log(srv)


def s04():
    env = {**MOCK, "MOCK_FAILURE_RATE": "0.5", "MOCK_FAILURE_KIND": "unavailable"}
    head(4, "Тимчасовий збій, повтор рятує (8 чернеток по черзі)", env)
    with Server("s04", env) as srv:
        stats = []
        for rid in ("d01", "d02", "d03", "d04", "d05", "d06", "d07", "d08"):
            draft_id, events = one(rid, show=False)
            snap = snapshot(draft_id)
            pauses = [d["pause"] for _, n, d in events if n == "status" and d.get("pause") is not None]
            stats.append((rid, snap["status"], snap["attempts"], pauses))
            say(f"  {rid}: {snap['status']}, спроб {snap['attempts']}, паузи {pauses}, "
                f"разом {snap['elapsed'].get('total')} с")
        done = sum(1 for s in stats if s[1] == "done")
        rescued = sum(1 for s in stats if s[1] == "done" and s[2] > 1)
        say(f"  підсумок: done {done}/8, з них врятовано повтором {rescued}; failed {8 - done}")
        say("  шлях однієї чернетки з повтором:")
        show_log(srv, "спроба", "пауза", "готово", "failed", limit=60)


def s05():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "unavailable"}
    head(5, "Збій назавжди", env)
    with Server("s05", env) as srv:
        draft_id, _ = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, attempts={snap['attempts']}, error={snap['error']}")
        show_log(srv)


def s06():
    env = {"LLM_PROVIDER": "openai", "LLM_API_KEY": "invalid-test-key", "LLM_FALLBACK": "mock",
           "MOCK_FAILURE_RATE": "0"}
    head(6, "Запасний варіант: невірний ключ → mock", env)
    with Server("s06a", env) as srv:
        draft_id, _ = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, provider={snap['provider']}, fallback={snap['fallback']}")
        show_log(srv)
    env = {"LLM_PROVIDER": "openai", "LLM_MODEL": "gemini-3.5-flash-lite", "LLM_FALLBACK": "gemini-3.1-flash-lite"}
    say(f"\nВаріант б: справжня модель без квоти → інша модель. Налаштування: {settings(env)}")
    with Server("s06b", env) as srv:
        draft_id, _ = one("d07")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, provider={snap['provider']}, model={snap['model']}, "
            f"fallback={snap['fallback']}")
        say(f"  текст: {snap['text']}")
        show_log(srv)


def s07():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "auth"}
    head(7, "Збій, який не повторюють (auth)", env)
    with Server("s07", env) as srv:
        draft_id, _ = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, attempts={snap['attempts']}, error={snap['error']}")
        show_log(srv)


def s08():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "rate_limit", "MOCK_RETRY_AFTER": "2"}
    head(8, "429 від провайдера, retry_after 2 с", env)
    with Server("s08a", env) as srv:
        one("d01")
        show_log(srv)
    env = {**env, "MOCK_RETRY_AFTER": "60"}
    say(f"\nВаріант б: retry_after більший за бюджет. Налаштування: {settings(env)}")
    with Server("s08b", env) as srv:
        one("d01")
        show_log(srv)


def s09():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "mid_stream"}
    head(9, "Обрив посеред потоку", env)
    with Server("s09a", env) as srv:
        draft_id, events = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, лишився текст «{snap['text']}»")
        show_log(srv)
    env = {**env, "MOCK_FAILURE_RATE": "0.5"}
    say(f"\nВаріант б: обрив іноді. Налаштування: {settings(env)}")
    with Server("s09b", env) as srv:
        for rid in ("d01", "d03", "d04", "d06", "d07", "d08"):
            draft_id, events = one(rid, show=False)
            snap = snapshot(draft_id)
            resets = sum(1 for _, n, d in events if n == "status" and d.get("reset"))
            ok = snap["text"] == next(s for s in json.loads((ROOT / "samples/requests.json").read_text(
                encoding="utf-8")) if s["id"] == rid)["reply_example"]
            say(f"  {rid}: {snap['status']}, спроб {snap['attempts']}, reset {resets}, "
                f"фінальний текст = повна відповідь без склейки: {ok}")


def s10():
    env = {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "timeout", "LLM_TIMEOUT": "3",
           "LLM_TOTAL_TIMEOUT": "8", "LLM_MAX_ATTEMPTS": "5"}
    head(10, "Бюджет часу на запит", env)
    with Server("s10", env) as srv:
        draft_id, _ = one("d01")
        snap = snapshot(draft_id)
        say(f"  знімок: status={snap['status']}, attempts={snap['attempts']} з 5, elapsed={snap['elapsed']}, "
            f"error={snap['error']}")
        show_log(srv)


def s11():
    env = {**MOCK, "MOCK_DELAY_MS": "300"}
    head(11, "Скасування під час генерації", env)
    with Server("s11", env) as srv:
        t0 = time.monotonic()
        draft_id = create("d04").json()["draft_id"]
        result = {}

        def cancel_after_deltas(name, data):
            if name == "delta":
                result["deltas"] = result.get("deltas", 0) + 1
                if result["deltas"] == 4 and "cancel" not in result:
                    r = httpx.post(f"{URL}/api/drafts/{draft_id}/cancel")
                    result["cancel"] = (round(time.monotonic() - t0, 2), r.status_code, r.json()["status"])

        events = follow(draft_id, t0, on_event=cancel_after_deltas)
        for line in path(events):
            say("    " + line)
        say(f"  cancel о {result['cancel'][0]} с → {result['cancel'][1]} {result['cancel'][2]}")
        time.sleep(1.5)
        snap = snapshot(draft_id)
        say(f"  через 1.5 с: status={snap['status']}, подій {snap['events']}, текст лишився: «{snap['text']}»")
        again = httpx.post(f"{URL}/api/drafts/{draft_id}/cancel")
        say(f"  скасувати ще раз → {again.status_code} {again.json()}")
        show_log(srv)


def s12():
    env = dict(MOCK)
    head(12, "Скасування завершеної", env)
    with Server("s12", env) as srv:
        draft_id, _ = one("d05", show=False)
        r = httpx.post(f"{URL}/api/drafts/{draft_id}/cancel")
        say(f"  POST /api/drafts/{draft_id}/cancel після done → {r.status_code} {r.json()}")
        r = httpx.post(f"{URL}/api/drafts/nope/cancel")
        say(f"  POST /api/drafts/nope/cancel → {r.status_code} {r.json()}")
        say(f"  знімок після спроби скасування: status={snapshot(draft_id)['status']}")


def s13():
    env = {**MOCK, "MOCK_DELAY_MS": "250"}
    head(13, "Перезавантаження сторінки посеред генерації", env)
    with Server("s13", env) as srv:
        t0 = time.monotonic()
        draft_id = create("d04").json()["draft_id"]
        part = follow(draft_id, t0, stop_after=lambda ev: sum(1 for e in ev if e[1] == "delta") >= 5)
        seen = len(part)
        text_before = "".join(d["text"] for _, n, d in part if n == "delta")
        say(f"  сторінка отримала {seen} подій і закрила зʼєднання о {part[-1][0]:.2f} с (F5); текст: «{text_before}»")
        time.sleep(2)
        snap = snapshot(draft_id)
        say(f"  через 2 с без жодного слухача: status={snap['status']}, символів {len(snap['text'])}")
        listed = [d["draft_id"] for d in httpx.get(URL + "/api/drafts").json()]
        say(f"  у списку останніх: {draft_id in listed}")
        again = follow(draft_id, time.monotonic())
        replay = "".join(d["text"] for _, n, d in again if n == "delta")
        done = next(d for _, n, d in again if n == "done")
        say(f"  відкрили зі списку (з початку): подій {len(again)}, перших {sum(1 for e in again if e[0] < 0.2)} "
            f"віддано одразу; текст відтворено повністю: {replay == done['text']}; кінцевий {again[-1][1]}")
        tail = follow(draft_id, time.monotonic(), since=seen)
        say(f"  перепідключення браузера з Last-Event-ID={seen}: подій {len(tail)}, перша id={seen + 1}, "
            f"без повторів: {seen + len(tail) == len(again)}")
        show_log(srv)


def s14():
    env = {**MOCK, "LLM_MAX_CONCURRENT": "2", "RATE_LIMIT_PER_MINUTE": "10"}
    head(14, "Пʼять поспіль (як кнопка «надіслати 5 поспіль»)", env)

    def burst(client):
        t0 = time.monotonic()
        responses = [None] * 5

        def post(i):
            responses[i] = create("d0" + str(i + 1), client)

        threads = [threading.Thread(target=post, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        accepted = [r.json()["draft_id"] for r in responses if r.status_code == 202]
        rejected = [(r.status_code, r.headers.get("Retry-After"), r.json()["error"]["message"])
                    for r in responses if r.status_code != 202]
        say(f"  прийнято {len(accepted)}, відхилено {len(rejected)} {rejected}")
        results = {}

        def watch(did):
            results[did] = follow(did, t0)

        watchers = [threading.Thread(target=watch, args=(d,)) for d in accepted]
        for w in watchers:
            w.start()
        for w in watchers:
            w.join()
        for did in accepted:
            ev = results[did]
            queued = [d.get("detail") for _, n, d in ev if n == "status" and d.get("status") == "queued"
                      and d.get("attempt")]
            run_at = next((t for t, n, d in ev if n == "status" and d.get("status") == "running"), None)
            say(f"    {did}: у черзі до моделі: {'так — ' + queued[0] if queued else 'ні'}; "
                f"почалась о {run_at:.2f} с, перший фрагмент {first_delta(ev):.2f} с, кінець {ev[-1][0]:.2f} с ({ev[-1][1]})")

    with Server("s14a", env) as srv:
        burst("burst")
        show_log(srv, "черг", "спроба 1")
    env = {**env, "RATE_LIMIT_PER_MINUTE": "3"}
    say(f"\nВаріант б: ліміт менший за 5. Налаштування: {settings(env)}")
    with Server("s14b", env) as srv:
        burst("burst")


def s15():
    env = {**MOCK, "MOCK_FIRST_DELAY_MS": "50", "MOCK_DELAY_MS": "1", "RATE_LIMIT_PER_MINUTE": "10"}
    head(15, "Ліміт на клієнта", env)
    with Server("s15", env) as srv:
        t0 = time.monotonic()
        codes = []
        for i in range(10):
            codes.append(create("d02", "operator-1").status_code)
            time.sleep(0.5)
        r = create("d02", "operator-1")
        retry = int(r.headers.get("Retry-After", "0"))
        say(f"  10 замовлень за {time.monotonic() - t0:.1f} с: {codes}")
        say(f"  11-те → {r.status_code}, Retry-After {retry}, {r.json()['error']}")
        other = create("d02", "operator-2")
        say(f"  інший клієнт у той самий момент → {other.status_code}")
        time.sleep(max(retry - 1.5, 0))
        early = create("d02", "operator-1")
        say(f"  за 1.5 с до вказаного часу → {early.status_code} (Retry-After {early.headers.get('Retry-After')})")
        time.sleep(1.6)
        late = create("d02", "operator-1")
        say(f"  через указаний час ({time.monotonic() - t0:.1f} с від першого) → {late.status_code}")
        show_log(srv, "HTTP 429")


def s16():
    env = {"LLM_PROVIDER": "openai", "LLM_FALLBACK": "none"}
    head(16, "Справжній провайдер (gemini-3.1-flash-lite), 8 звернень по черзі", env)
    with Server("s16", env) as srv:
        rows = []
        for rid in ("d01", "d02", "d03", "d04", "d05", "d06", "d07", "d08"):
            t0 = time.monotonic()
            draft_id = create(rid, "real").json()["draft_id"]
            events = follow(draft_id, t0)
            snap = snapshot(draft_id)
            deltas = sum(1 for e in events if e[1] == "delta")
            rows.append((rid, snap, first_delta(events), events[-1][0], deltas))
            say(f"  {rid}: {snap['status']}, спроб {snap['attempts']}, перший фрагмент {first_delta(events) or 0:.2f} с "
                f"(сервер {snap['elapsed'].get('first_token')}), разом {events[-1][0]:.2f} с, фрагментів {deltas}, "
                f"токени {snap['usage']}, попередження {snap['warnings']}")
            say(f"      «{snap['text']}»")
            time.sleep(1)
        firsts = sorted(r[2] for r in rows if r[2])
        totals = sorted(r[3] for r in rows)
        say(f"  перший фрагмент: мін {firsts[0]:.2f}, медіана {firsts[len(firsts) // 2]:.2f}, макс {firsts[-1]:.2f} с")
        say(f"  разом: мін {totals[0]:.2f}, медіана {totals[len(totals) // 2]:.2f}, макс {totals[-1]:.2f} с")


def s17():
    env = {**MOCK, "LLM_API_KEY": "", "LLM_BASE_URL": ""}
    head(17, "Без ключа", env)
    with Server("s17", env) as srv:
        say(f"  /api/health → {httpx.get(URL + '/api/health').json()}")
        one("d02")
    env2 = {"LLM_PROVIDER": "openai", "LLM_API_KEY": "", "LLM_FALLBACK": "none"}
    say(f"\nДля порівняння — openai без ключа. Налаштування: {settings(env2)}")
    with Server("s17b", env2) as srv:
        draft_id, _ = one("d02")


SCENARIOS = {1: s01, 2: s02, 3: s03, 4: s04, 5: s05, 6: s06, 7: s07, 8: s08, 9: s09, 10: s10,
             11: s11, 12: s12, 13: s13, 14: s14, 15: s15, 16: s16, 17: s17}

if __name__ == "__main__":
    os.chdir(ROOT)
    chosen = [int(a) for a in sys.argv[1:]] or list(SCENARIOS)
    for n in chosen:
        try:
            SCENARIOS[n]()
        except Exception as exc:  # noqa: BLE001
            say(f"  !! сценарій {n} не пройшов: {type(exc).__name__}: {exc}")
    say("\n(Сценарій 18 — редагування — лише на сторінці, див. опис.)")
    name = OUT if not sys.argv[1:] else OUT.with_name(f"results_scenarios_{'_'.join(sys.argv[1:])}.txt")
    name.write_text("\n".join(_out) + "\n", encoding="utf-8")
