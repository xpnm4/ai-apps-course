"""Сценарії з eval/README.md: журнал, вартість, кеш, бюджет.

Запуск з папки pr11:  python eval/run_scenarios.py [номери сценаріїв]

Кожен сценарій запускає застосунок окремим процесом uvicorn зі своїми
налаштуваннями поверх .env, замовляє чернетки через API (або
eval/replay.py) і показує, що про це записано в журнал logs/app.jsonl:
рядки журналу як є і числа eval/analyze.py. Вивід — у консоль і
eval/results_scenarios.txt. Стан кешу й бюджету сценаріїв — в окремих
файлах state/eval-*.json, щоб не чіпати робочий.
"""

import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LOG = ROOT / "logs" / "app.jsonl"
OUTS = ROOT / "eval" / "logs"
STATE = ROOT / "state"
PORT = 8041
URL = f"http://127.0.0.1:{PORT}"
OUT = ROOT / "eval" / "results_scenarios.txt"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

_out = []

MOCK = {"LLM_PROVIDER": "mock", "LLM_FALLBACK": "none", "MOCK_FAILURE_RATE": "0", "MOCK_FIRST_DELAY_MS": "600",
        "MOCK_DELAY_MS": "40", "RATE_LIMIT_PER_MINUTE": "100", "CACHE_ENABLED": "1",
        "CACHE_FILE": "state/eval-cache.json", "BUDGET_FILE": "state/eval-budget.json", "BUDGET_DAILY_USD": "1.00",
        "PROMPT_VERSION": "drafts-v1"}


def say(text=""):
    print(text, flush=True)
    _out.append(str(text))


def settings(env):
    return ", ".join(f"{k}={v}" for k, v in env.items() if "KEY" not in k)


class Server:
    def __init__(self, name, env):
        self.name, self.env = name, env

    def __enter__(self):
        OUTS.mkdir(parents=True, exist_ok=True)
        self.out = open(OUTS / f"{self.name}.out", "w", encoding="utf-8")
        env = {**os.environ, **self.env, "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)],
                                     cwd=ROOT, env=env, stdout=self.out, stderr=subprocess.STDOUT)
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
        self.out.close()


def mark() -> int:
    return LOG.stat().st_size if LOG.exists() else 0


def records(since: int, **match) -> list[dict]:
    rows = [json.loads(x) for x in LOG.read_bytes()[since:].decode("utf-8").splitlines() if x.strip()]
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def show(rows, limit=30, skip=("ts", "logger", "client", "prompt_version", "exc")):
    for r in rows[:limit]:
        say("    " + json.dumps({k: v for k, v in r.items() if k not in skip}, ensure_ascii=False))
    if len(rows) > limit:
        say(f"    … ще {len(rows) - limit}")


def create(sample="d01", client="eval", fresh=False):
    return httpx.post(URL + "/api/drafts", json={"request_id": sample, "client": client, "fresh": fresh}, timeout=10)


def wait(draft_id, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        snap = httpx.get(f"{URL}/api/drafts/{draft_id}", timeout=10).json()
        if snap["status"] in ("done", "failed", "cancelled"):
            return snap
        time.sleep(0.1)
    raise RuntimeError(f"{draft_id} не завершилась")


def events(draft_id):
    out = []
    with httpx.stream("GET", f"{URL}/api/drafts/{draft_id}/events", timeout=120) as r:
        name = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: ") and name:
                out.append((name, json.loads(line[6:])))
                name = None
    return out


def seen(draft_id):
    """Що бачив оператор: події чернетки без фрагментів тексту."""
    parts = []
    deltas = 0
    for name, data in events(draft_id):
        if name == "delta":
            deltas += 1
            continue
        if name == "done":
            data = {k: data[k] for k in ("provider", "attempts", "cached", "cost", "cost_estimated", "elapsed", "warnings")
                    if k in data}
        parts.append(f"{name} {json.dumps(data, ensure_ascii=False)}")
    say(f"    оператор бачив: фрагментів {deltas}; " + " | ".join(parts))


def py(*args, timeout=600):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=timeout)
    return (r.stdout + r.stderr).rstrip()


def analyze(section, since_ts, *extra):
    say(py("eval/analyze.py", "--since", since_ts, "--section", section, *extra))


def now_ts():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def reset_state(*names):
    for name in names:
        for suffix in ("", ".tmp"):
            p = STATE / (name + suffix)
            if p.exists():
                p.unlink()


def usage():
    return httpx.get(URL + "/api/usage", timeout=10).json()


def head(n, title, env):
    say("")
    say("=" * 100)
    say(f"Сценарій {n}. {title}")
    say(f"  налаштування: {settings(env)}")


# ----------------------------------------------------------------------------- сценарії

def s1():
    env = MOCK
    head(1, "Траса однієї чернетки", env)
    with Server("s01", env):
        r = create("d01", fresh=True)
        rid, did = r.headers["X-Request-ID"], r.json()["draft_id"]
        say(f"  POST /api/drafts → {r.status_code}, X-Request-ID {rid}, draft_id {did}")
        wait(did)
        seen(did)
    say(f"  python eval/analyze.py --trace {rid}")
    say(py("eval/analyze.py", "--trace", rid))
    say(f"  те саме за draft_id ({did}) дає ті самі записи: "
        f"{py('eval/analyze.py', '--trace', did) == py('eval/analyze.py', '--trace', rid)}")


def s2():
    env = {**MOCK, "MOCK_FAILURE_RATE": "0.6", "CACHE_ENABLED": "0"}
    head(2, "Чернетка з трьома спробами", env)
    since = mark()
    with Server("s02", env):
        for i in range(1, 40):
            r = create("d03", client="s2", fresh=True)
            snap = wait(r.json()["draft_id"])
            if snap["status"] == "done" and snap["attempts"] == 3:
                say(f"  знайдено з {i}-ї чернетки: {snap['draft_id']}, X-Request-ID {r.headers['X-Request-ID']}")
                seen(snap["draft_id"])
                break
        else:
            say("  чернетки 2 збої + успіх не трапилося за 39 замовлень")
            return
    rows = records(since, draft_id=snap["draft_id"])
    say("  записи журналу цієї чернетки (без llm.attempt.start):")
    show([x for x in rows if x["event"] != "llm.attempt.start"])


def s3():
    head(3, "Секрети й особисті дані в журналі", {})
    from app import samples
    text = LOG.read_text(encoding="utf-8")
    key = ""
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("LLM_API_KEY="):
            key = line.split("=", 1)[1].strip()
    checks = {"значення LLM_API_KEY": key, "префікс ключів Google": "AI" + "za"}
    for s in samples.all_samples():
        surname = s["customer"].split()[-1]
        checks[f"прізвище {s['id']}"] = surname
    numbers = set()
    words = set()
    for s in samples.all_samples():
        numbers.update(re.findall(r"\d{5,}", s["text"] + " ".join(s["facts"])))
        numbers.update(re.findall(r"R-\d+", " ".join(s["facts"])))
        words.update(w for w in re.findall(r"[А-Яа-яІіЇїЄєҐґʼ'-]{9,}", s["text"]))
    for n in sorted(numbers):
        checks[f"номер {n}"] = n
    for w in sorted(words)[:25]:
        checks[f"слово «{w}»"] = w
    found = {name: text.count(value) for name, value in checks.items() if value and value in text}
    say(f"  журнал {LOG.relative_to(ROOT)}: {LOG.stat().st_size} байт, {text.count(chr(10))} записів")
    say(f"  перевірено рядків: {len(checks)} (ключ, префікс ключа, {len(samples.all_samples())} прізвищ, "
        f"{len(numbers)} номерів, {min(25, len(words))} слів зі звернень)")
    say(f"  знайдено: {found or 'нічого'}")
    say("  а що є — поля одного запису llm.attempt:")
    sample = next(json.loads(x) for x in text.splitlines() if '"llm.attempt"' in x and '"ok"' in x)
    say("    " + ", ".join(sample))
    dropped = text.count('"dropped"')
    say(f"  записів, де event() відкинув поле не з білого списку: {dropped}")


def s4():
    env = {**MOCK, "MOCK_FAILURE_RATE": "0.5", "MOCK_FAILURE_KIND": "unavailable", "CACHE_ENABLED": "0"}
    head(4, "Збої в журналі", env)
    since_ts = now_ts()
    with Server("s04a", env):
        ids = [create(f"d0{1 + i % 8}", client="s4", fresh=True).json()["draft_id"] for i in range(15)]
        snaps = [wait(i) for i in ids]
    say("  15 замовлень, unavailable 50 %: " + ", ".join(f"{s['status']}/{s['attempts']}" for s in snaps))
    env2 = {**env, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "auth"}
    say(f"  потім: {settings({'MOCK_FAILURE_RATE': '1', 'MOCK_FAILURE_KIND': 'auth'})}, 3 замовлення")
    since = mark()
    with Server("s04b", env2):
        ids = [create("d02", client="s4", fresh=True).json()["draft_id"] for _ in range(3)]
        snaps = [wait(i) for i in ids]
    say("  auth: " + ", ".join(f"{s['status']}/{s['attempts']} спроба, {s['error']['kind']}" for s in snaps))
    show([r for r in records(since) if r["event"] in ("llm.attempt", "llm.request")][:4])
    analyze("failed", since_ts)


def s5():
    head(5, "Повільні", {**MOCK, "MOCK_FIRST_DELAY_MS": "600 → 3000"})
    since_ts = now_ts()
    with Server("s05a", {**MOCK, "CACHE_ENABLED": "0"}):
        for i in range(8):
            wait(create(f"d0{1 + i % 8}", client="s5", fresh=True).json()["draft_id"])
    with Server("s05b", {**MOCK, "CACHE_ENABLED": "0", "MOCK_FIRST_DELAY_MS": "3000"}):
        for i in range(3):
            wait(create(f"d0{1 + i}", client="s5", fresh=True).json()["draft_id"])
    analyze("slow", since_ts)


def s6():
    env = {**MOCK, "LLM_MAX_CONCURRENT": "1"}
    head(6, "Черга одночасності", env)
    since_ts = now_ts()
    since = mark()
    with Server("s06", env):
        say(py("eval/replay.py", "--base", URL, "--orders", "6", "--concurrency", "3", "--fresh", "--client", "s6"))
    queued = records(since, event="llm.queued")
    say(f"  записів llm.queued: {len(queued)}; приклад:")
    show(queued[:2])
    show([r for r in records(since, event="llm.request")][:6])
    analyze("slow", since_ts)


def s7():
    env = {**MOCK, "CACHE_ENABLED": "0"}
    head(7, "Без кешу (replay 20, seed 1)", env)
    reset_state("eval-cache.json")
    with Server("s07", env):
        say(py("eval/replay.py", "--base", URL, "--orders", "20", "--seed", "1", "--client", "s7",
               "--out", "eval/replay-nocache.json"))


def s8():
    env = MOCK
    head(8, "З кешем (той самий seed) і порівняння", env)
    reset_state("eval-cache.json")
    since_ts = now_ts()
    with Server("s08", env):
        say(py("eval/replay.py", "--base", URL, "--orders", "20", "--seed", "1", "--client", "s8",
               "--out", "eval/replay-cache.json"))
    say(py("eval/replay.py", "--compare", "eval/replay-nocache.json", "eval/replay-cache.json"))
    analyze("cache", since_ts)


def s9():
    env = MOCK
    head(9, "Пʼять одночасно з кешем (як кнопка «надіслати 5 поспіль»)", env)
    reset_state("eval-cache.json")
    since = mark()
    with Server("s09", env):
        responses = [None] * 5

        def one(i):
            responses[i] = create("d03", client="burst")

        threads = [threading.Thread(target=one, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ids = [r.json()["draft_id"] for r in responses]
        snaps = [wait(i) for i in ids]
        say("  " + "; ".join(f"{s['draft_id']} {s['status']} cached={s['cached']} cost={s['cost']} "
                             f"elapsed={s['elapsed']}" for s in snaps))
        waiting = next((s for s in snaps if s["cached"]), None)
        if waiting:
            say(f"  чернетка, що чекала ({waiting['draft_id']}):")
            seen(waiting["draft_id"])
        say(f"  /api/usage cache: {usage()['cache']}")
    starts = records(since, event="llm.attempt.start")
    say(f"  звертань до провайдера (llm.attempt.start): {len(starts)}")
    show([r for r in records(since) if r["event"].startswith("cache.")])


def s10():
    env = MOCK
    head(10, "«Повторити» (fresh) і потім «Скласти чернетку»", env)
    reset_state("eval-cache.json")
    since = mark()
    with Server("s10", env):
        first = wait(create("d02").json()["draft_id"])
        again = wait(create("d02", fresh=True).json()["draft_id"])
        third = wait(create("d02").json()["draft_id"])
        for title, s in (("«Скласти чернетку»", first), ("«Повторити» (fresh=true)", again),
                         ("знову «Скласти чернетку»", third)):
            say(f"  {title}: {s['draft_id']} cached={s['cached']} cost={s['cost']} fresh={s['fresh']}")
        say(f"  /api/usage cache: {usage()['cache']}")
    show([r for r in records(since) if r["event"].startswith("cache.")])


def s11():
    head(11, "Нова версія prompt", {**MOCK, "PROMPT_VERSION": "drafts-v1 → drafts-v2"})
    reset_state("eval-cache.json")
    since = mark()
    for version in ("drafts-v1", "drafts-v1", "drafts-v2"):
        with Server("s11", {**MOCK, "PROMPT_VERSION": version}):
            health = httpx.get(URL + "/api/health").json()
            s = wait(create("d04").json()["draft_id"])
            say(f"  PROMPT_VERSION={version}: prompt_version {health['prompt_version']}, d04 cached={s['cached']}")
    show([r for r in records(since) if r["event"].startswith("cache.")], skip=("ts", "logger", "client"))


def s12():
    env = {**MOCK, "CACHE_TTL_SECONDS": "20"}
    head(12, "Термін життя кешу 20 с", env)
    reset_state("eval-cache.json")
    since = mark()
    with Server("s12", env):
        a = wait(create("d05").json()["draft_id"])
        time.sleep(5)
        b = wait(create("d05").json()["draft_id"])
        time.sleep(17)
        c = wait(create("d05").json()["draft_id"])
        say(f"  0 с: cached={a['cached']}; ~6 с: cached={b['cached']}; ~24 с: cached={c['cached']}")
    show([r for r in records(since) if r["event"].startswith("cache.")])


BUDGET_SMALL = {**MOCK, "BUDGET_DAILY_USD": "0.01", "BUDGET_FILE": "state/eval-budget-small.json",
                "CACHE_FILE": "state/eval-cache-budget.json"}


def s13_14_15():
    head(13, "Попередження про бюджет", BUDGET_SMALL)
    reset_state("eval-budget-small.json", "eval-cache-budget.json")
    since = mark()
    with Server("s13", BUDGET_SMALL):
        wait(create("d06").json()["draft_id"])                       # ця потрапить у кеш
        n = 1
        while not usage()["budget"]["warning"] and n < 80:
            r = create(f"d0{1 + n % 5}", client="s13", fresh=True)
            if r.status_code != 202:
                say(f"  відмова до попередження: {r.status_code} {r.json()}")
                break
            wait(r.json()["draft_id"])
            n += 1
        u = usage()["budget"]
        say(f"  після {n} чернеток: {u}")
        show(records(since, event="budget.warning"))
        s = wait(create("d07", client="s13", fresh=True).json()["draft_id"])
        say(f"  наступна чернетка ще генерується: {s['status']}, cost {s['cost']}")

        head(14, "Бюджет вичерпано", BUDGET_SMALL)
        last = None
        for _ in range(80):
            r = create("d08", client="s14", fresh=True)
            if r.status_code == 429:
                last = r
                break
            s = wait(r.json()["draft_id"])
            if s["status"] == "failed":
                say(f"  чернетка {s['draft_id']} → failed: {s['error']}")
        say(f"  /api/usage: {usage()['budget']}")
        if last is not None:
            say(f"  POST fresh → {last.status_code}, Retry-After {last.headers.get('Retry-After')}, "
                f"X-Request-ID {last.headers.get('X-Request-ID')}")
            say(f"    тіло: {json.dumps(last.json(), ensure_ascii=False)}")
        hit = create("d06", client="s14")
        say(f"  те саме звернення без fresh, яке є в кеші (d06): {hit.status_code}")
        if hit.status_code == 202:
            s = wait(hit.json()["draft_id"])
            say(f"    → {s['status']}, cached={s['cached']}, cost={s['cost']}")
        for sample in ("d05", "d08"):
            miss = create(sample, client="s14")
            if miss.status_code == 202:
                s = wait(miss.json()["draft_id"])
                outcome = f"{s['status']} cached={s['cached']} {s.get('error') or ''} cost={s['cost']}"
            else:
                outcome = json.dumps(miss.json(), ensure_ascii=False)
            say(f"  інше звернення без fresh ({sample}, замовлялося вище з fresh): {miss.status_code} {outcome}")
        say(f"  /api/usage після: {usage()['budget']}")
        show([r for r in records(since) if r["event"] in ("budget.exceeded", "budget.rejected", "draft.failed")][:5])

    head(15, "Перезапуск після вичерпання", BUDGET_SMALL)
    say(f"  state/eval-budget-small.json: {(STATE / 'eval-budget-small.json').read_text(encoding='utf-8')}")
    with Server("s15", BUDGET_SMALL):
        say(f"  після перезапуску /api/usage: {usage()['budget']}")
        r = create("d01", client="s15", fresh=True)
        say(f"  POST fresh → {r.status_code} {json.dumps(r.json(), ensure_ascii=False)}")


def s16():
    from app import costs, drafting, samples
    request = drafting.build_request(samples.get("d01"))
    prompt = "".join(m["content"] for m in request.messages)
    env = {**MOCK, "BUDGET_DAILY_USD": "0.01", "BUDGET_FILE": "state/eval-budget-16.json"}
    head(16, "Два одночасні на залишок", env)
    one = costs.max_cost(prompt, request.max_tokens)
    from app import budget
    day = budget._today()
    spent = round(0.01 - one * 1.5, 8)
    STATE.mkdir(exist_ok=True)
    (STATE / "eval-budget-16.json").write_text(json.dumps({"day": day, "spent": spent, "calls": 0, "warned": True,
                                                           "exceeded": False}), encoding="utf-8")
    say(f"  резерв однієї спроби (вхід за довжиною + 600 токенів виходу): {one:.6f} $; "
        f"витрачено {spent:.6f} з 0.01, залишок {0.01 - spent:.6f} $ — на одну спробу, не на дві")
    since = mark()
    with Server("s16", env):
        say(py("eval/replay.py", "--base", URL, "--orders", "2", "--concurrency", "2", "--fresh", "--client", "s16",
               "--seed", "4"))
        say(f"  /api/usage: {usage()['budget']}")
    show([r for r in records(since) if r["event"] in ("budget.rejected", "llm.attempt", "draft.failed", "draft.done")])


def s17():
    env = {"LLM_PROVIDER": "openai", "LLM_FALLBACK": "none", "RATE_LIMIT_PER_MINUTE": "100",
           "CACHE_FILE": "state/eval-cache-real.json", "BUDGET_FILE": "state/eval-budget.json"}
    head(17, "Справжній провайдер, 10 замовлень --fresh", env)
    since_ts = now_ts()
    since = mark()
    with Server("s17", env):
        say(py("eval/replay.py", "--base", URL, "--orders", "10", "--fresh", "--seed", "3", "--client", "s17",
               "--out", "eval/replay-real.json"))
    attempts = [r for r in records(since, event="llm.attempt") if r.get("status") == "ok"]
    say("  llm.attempt (ok), перші 3:")
    show(attempts[:3])
    created = {r["draft_id"]: r for r in records(since, event="draft.created")}
    ratios_in = [created[a["draft_id"]]["prompt_chars"] / a["tokens_in"] for a in attempts if a.get("tokens_in")]
    ratios_out = [a["text_chars"] / a["tokens_out"] for a in attempts if a.get("tokens_out")]
    if ratios_in:
        say(f"  символів на токен: вхід {min(ratios_in):.2f}–{max(ratios_in):.2f}, вихід "
            f"{min(ratios_out):.2f}–{max(ratios_out):.2f} (для оцінки без usage беру 2.5)")
    say(f"  оцінок серед них: {sum(1 for a in attempts if a.get('cost_estimated'))}; "
        f"кешовано провайдером токенів: {sum(a.get('cached_tokens') or 0 for a in attempts)}")
    analyze("spend", since_ts)


def s18():
    head(18, "Вартість без usage: обрив і скасування", {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "mid_stream"})
    since = mark()
    with Server("s18a", {**MOCK, "MOCK_FAILURE_RATE": "1", "MOCK_FAILURE_KIND": "mid_stream"}):
        before = usage()["budget"]["spent"]
        s = wait(create("d01", client="s18", fresh=True).json()["draft_id"])
        after = usage()["budget"]["spent"]
        say(f"  обрив: {s['status']}, спроб {s['attempts']}, cost {s['cost']}, оцінка {s['cost_estimated']}; "
            f"бюджет {before:.6f} → {after:.6f} $")
    show([r for r in records(since) if r["event"] in ("llm.attempt", "llm.request")])
    env = {**MOCK, "MOCK_DELAY_MS": "300"}
    say(f"  скасування посеред генерації: {settings({'MOCK_DELAY_MS': '300'})}")
    since = mark()
    with Server("s18b", env):
        before = usage()["budget"]["spent"]
        did = create("d02", client="s18", fresh=True).json()["draft_id"]
        time.sleep(1.8)
        httpx.post(f"{URL}/api/drafts/{did}/cancel")
        time.sleep(0.6)
        s = httpx.get(f"{URL}/api/drafts/{did}").json()
        after = usage()["budget"]["spent"]
        say(f"  скасування: {s['status']}, текст {len(s['text'])} символів, cost {s['cost']}, оцінка "
            f"{s['cost_estimated']}; бюджет {before:.6f} → {after:.6f} $")
    show([r for r in records(since) if r["event"] in ("llm.attempt", "llm.request", "draft.cancelled",
                                                      "draft.cancel_requested")])


def s19():
    head(19, "Журнал за весь прогін", {})
    say(py("eval/analyze.py"))


SCENARIOS = {1: s1, 2: s2, 4: s4, 5: s5, 6: s6, 7: s7, 8: s8, 9: s9, 10: s10, 11: s11, 12: s12, 13: s13_14_15,
             16: s16, 17: s17, 18: s18, 3: s3, 19: s19}


def main():
    wanted = [int(a) for a in sys.argv[1:]] or list(SCENARIOS)
    say(f"Прогін {datetime.datetime.now().isoformat(timespec='seconds')}; журнал {LOG.relative_to(ROOT)}")
    try:
        for n in wanted:
            SCENARIOS[n]()
    finally:
        OUT.write_text("\n".join(_out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
