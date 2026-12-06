"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow
    python eval/analyze.py --trace 1a2b3c4d5e6f     # один запит: request_id або draft_id

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _dist(name: str, values: list[float]) -> None:
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        print(f"  {name:<14} даних немає")
        return
    print(f"  {name:<14} n={len(values):<4} p50 {_fmt(percentile(values, .5))}  p90 {_fmt(percentile(values, .9))}  "
          f"p95 {_fmt(percentile(values, .95))}  max {_fmt(max(values))} с")


def _events(records: list[dict], name: str) -> list[dict]:
    return [r for r in records if r.get("event") == name]


def _attempts(records: list[dict]) -> list[dict]:
    """Кінцеві записи спроб (`llm.attempt`, не `.start`)."""
    return _events(records, "llm.attempt")


def _requests(records: list[dict]) -> list[dict]:
    return _events(records, "llm.request")


def _money(value) -> str:
    return "—" if value is None else f"{value:.6f} $"


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    attempts = _attempts(records)
    requests = [r for r in _requests(records) if not r.get("cached")]
    print("спроби до провайдера (llm.attempt):")
    _dist("до 1-го фрагм.", [a.get("first_token") for a in attempts if a.get("status") == "ok"])
    _dist("тривалість", [a.get("duration") for a in attempts])
    print("чернетки без кешу (llm.request) — те, що бачить оператор:")
    _dist("до 1-го фрагм.", [r.get("first_token") for r in requests])
    _dist("разом", [r.get("duration") for r in requests])
    _dist("у черзі", [r.get("queue_wait") or 0.0 for r in requests])
    queued = [r for r in requests if r.get("queue_wait")]
    print(f"  чекали в черзі одночасності: {len(queued)} з {len(requests)}")

    print("10 найдовших чернеток:")
    print(f"  {'разом':>6} {'1-й':>5} {'черга':>5} {'спроб':>5}  {'статус':<9} {'провайдер/модель':<34} request_id / draft_id")
    for r in sorted(requests, key=lambda x: x.get("duration") or 0, reverse=True)[:10]:
        who = f"{r.get('provider') or '—'}/{r.get('model') or '—'}"
        print(f"  {_fmt(r.get('duration')):>6} {_fmt(r.get('first_token')):>5} {_fmt(r.get('queue_wait')):>5} "
              f"{_fmt(r.get('attempts')):>5}  {str(r.get('status')) + ('/' + r['kind'] if r.get('kind') else ''):<9} "
              f"{who:<34} {r.get('request_id')} / {r.get('draft_id')}")

    print("за провайдером і годиною (спроби, p50 / max тривалості):")
    rows = defaultdict(list)
    for a in attempts:
        rows[(a.get("provider"), a.get("model"), str(a.get("ts", ""))[:13])].append(a.get("duration") or 0)
    for (provider, model, hour), values in sorted(rows.items(), key=lambda x: x[0][2]):
        print(f"  {hour}h  {provider}/{model}: {len(values)} спроб, p50 {_fmt(percentile(values, .5))}, "
              f"max {_fmt(max(values))} с")


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    attempts = _attempts(records)
    bad = [a for a in attempts if a.get("status") == "error"]
    print(f"спроб усього {len(attempts)}, невдалих {len(bad)}")
    for kind, items in sorted(group(bad, "kind").items(), key=lambda x: -len(x[1])):
        cost = sum(a.get("cost") or 0 for a in items)
        print(f"  {kind:<12} {len(items):>4}   вартість {_money(cost)}   приклад: {items[0].get('detail')}")
    finals = [r for r in _requests(records) if r.get("status") == "error"]
    print(f"остаточні збої чернеток: {len(finals)}")
    for kind, items in sorted(group(finals, "kind").items(), key=lambda x: -len(x[1])):
        ids = ", ".join(f"{r.get('draft_id')}" for r in items[:5])
        print(f"  {kind:<12} {len(items):>4}   напр. {ids}")
    cancelled = [r for r in _requests(records) if r.get("status") == "cancelled"]
    if cancelled:
        print(f"скасовано оператором: {len(cancelled)}, витрачено на них {_money(sum(r.get('cost') or 0 for r in cancelled))}")

    by_draft = group([a for a in attempts if a.get("draft_id")], "draft_id")
    first_failed = [d for d, items in by_draft.items() if items and items[0].get("status") == "error"]
    outcome = {r.get("draft_id"): r for r in _requests(records)}
    saved = [d for d in first_failed if outcome.get(d, {}).get("status") == "ok"]
    print(f"чернеток із невдалою першою спробою: {len(first_failed)}; врятовано повтором чи запасним: {len(saved)}"
          + (f" ({len(saved) / len(first_failed):.0%})" if first_failed else ""))
    wasted = sum(a.get("cost") or 0 for a in bad)
    total = sum(a.get("cost") or 0 for a in attempts)
    print(f"вартість невдалих спроб: {_money(wasted)}" + (f" — {wasted / total:.1%} усіх витрат" if total else ""))
    errors = [r for r in records if r.get("level") == "ERROR"]
    print(f"записів рівня ERROR: {len(errors)} ({dict(Counter(r.get('event') for r in errors))})")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    keyed = [r for r in records if r.get("event") in ("cache.hit", "cache.miss", "cache.bypass") and r.get("cache_key")]
    print("ключі кешу, що траплялися більше одного разу (влучання / промахи / обходи):")
    by_key = group(keyed, "cache_key")
    rows = sorted(((k, v) for k, v in by_key.items() if len(v) > 1), key=lambda x: -len(x[1]))
    for key, items in rows[:10]:
        kinds = Counter(r["event"].split(".")[1] for r in items)
        samples = sorted({str(r.get("sample_id")) for r in items})
        print(f"  {key}  {len(items):>3} разів  hit {kinds['hit']} / miss {kinds['miss']} / bypass {kinds['bypass']}"
              f"  звернення {', '.join(samples)}")
    if not rows:
        print("  немає")
    print("той самий prompt (prompt_hash) у draft.created за зверненням:")
    created = _events(records, "draft.created")
    for sample, items in sorted(group(created, "sample_id").items(), key=lambda x: str(x[0])):
        hashes = Counter(r.get("prompt_hash") for r in items)
        print(f"  {sample}: {len(items)} чернеток, різних prompt {len(hashes)}, fresh {sum(1 for r in items if r.get('fresh'))}")

    multi = [r for r in _requests(records) if (r.get("attempts") or 0) > 1]
    print(f"чернеток із кількома спробами: {len(multi)}")
    for r in multi[:10]:
        print(f"  {r.get('draft_id')}  спроб {r.get('attempts')}  {r.get('status')}"
              f"{'/' + r['kind'] if r.get('kind') else ''}  вартість {_money(r.get('cost'))}"
              f"{' (оцінка)' if r.get('cost_estimated') else ''}")

    print("клієнти з серіями (≥5 замовлень за хвилину) і відмови ліміту:")
    rejected = Counter(r.get("client") for r in _events(records, "rate_limit.rejected"))
    for who, items in group(created, "client").items():
        minutes = Counter(str(r.get("ts", ""))[:16] for r in items)
        peak = max(minutes.values()) if minutes else 0
        if peak >= 5 or rejected.get(who):
            print(f"  {who}: замовлень {len(items)}, найбільше за хвилину {peak}, відмов 429 {rejected.get(who, 0)}")


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = _attempts(records)
    total = sum(a.get("cost") or 0 for a in attempts)
    print(f"разом за спробами: {_money(total)}; спроб {len(attempts)}")

    def table(title: str, key) -> None:
        print(title)
        rows = defaultdict(lambda: [0, 0.0, 0, 0, 0])
        for a in attempts:
            row = rows[key(a)]
            row[0] += 1
            row[1] += a.get("cost") or 0
            row[2] += a.get("tokens_in") or 0
            row[3] += a.get("tokens_out") or 0
            row[4] += 1 if a.get("cost_estimated") else 0
        for name, (n, cost, tin, tout, est) in sorted(rows.items(), key=lambda x: str(x[0])):
            print(f"  {str(name):<32} спроб {n:>4}  {_money(cost):>13}  токени {tin:>7} / {tout:>6}"
                  + (f"  оцінок {est}" if est else ""))

    table("за днем:", lambda a: str(a.get("ts", ""))[:10])
    table("за моделлю:", lambda a: f"{a.get('provider')}/{a.get('model')}")
    table("за клієнтом:", lambda a: a.get("client"))

    drafts = [r for r in _requests(records) if r.get("status") == "ok"]
    paid = [r for r in drafts if not r.get("cached")]
    if paid:
        costs = [r.get("cost") or 0 for r in paid]
        print(f"чернетка без кешу: середня {_money(sum(costs) / len(costs))}, p50 {_money(percentile(costs, .5))}, "
              f"max {_money(max(costs))} (n={len(paid)})")
    failed_cost = sum(a.get("cost") or 0 for a in attempts if a.get("status") == "error")
    fallback_cost = sum(a.get("cost") or 0 for a in attempts if a.get("fallback"))
    if total:
        print(f"на спроби зі збоєм: {_money(failed_cost)} ({failed_cost / total:.1%}); "
              f"на запасний варіант: {_money(fallback_cost)} ({fallback_cost / total:.1%})")
    estimated = [a for a in attempts if a.get("cost_estimated")]
    unknown = [a for a in attempts if a.get("cost") is None]
    print(f"спроб з оцінкою замість usage: {len(estimated)}; без вартості: {len(unknown)}")
    for event in ("budget.warning", "budget.exceeded"):
        for r in _events(records, event):
            print(f"  {r.get('ts')}  {event}  витрачено {r.get('spent')} з {r.get('limit')}")
    rejected = _events(records, "budget.rejected")
    if rejected:
        print(f"відмов через бюджет: {len(rejected)}")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    hits, misses = _events(records, "cache.hit"), _events(records, "cache.miss")
    bypass, stores = _events(records, "cache.bypass"), _events(records, "cache.store")
    waits = _events(records, "cache.wait")
    looked = len(hits) + len(misses)
    print(f"влучань {len(hits)}, промахів {len(misses)}, обходів (fresh) {len(bypass)}, записано {len(stores)}"
          + (f"; частка влучань {len(hits) / looked:.0%}" if looked else ""))
    print(f"чекали на однаковий запит у польоті: {len(waits)}, з них отримали з кешу "
          f"{sum(1 for h in hits if h.get('waited'))}")
    saved = sum(h.get("saved_cost") or 0 for h in hits)
    print(f"заощаджено: звертань до провайдера {len(hits)}, грошей {_money(saved)}")
    paid = sum(a.get("cost") or 0 for a in _attempts(records))
    if paid or saved:
        print(f"без кешу було б {_money(paid + saved)} замість {_money(paid)} ({saved / (paid + saved):.0%} менше)")
    ages = [h.get("age") for h in hits if isinstance(h.get("age"), (int, float))]
    if ages:
        print(f"вік записів при влучанні: p50 {_fmt(percentile(ages, .5), 1)} с, max {_fmt(max(ages), 1)} с")
    print("звернення, які найчастіше бралися з кешу:")
    for sample, n in Counter(h.get("sample_id") for h in hits).most_common(5):
        print(f"  {sample}: {n}")
    versions = Counter(r.get("prompt_version") for r in misses + hits)
    if len(versions) > 1:
        print("версії prompt серед звертань до кешу:", dict(versions))


def trace(records: list[dict], ident: str) -> None:
    """Усі записи одного запиту: за `request_id` або `draft_id`."""
    ids = {ident}
    for r in records:
        if ident in (r.get("request_id"), r.get("draft_id")):
            if r.get("draft_id"):
                ids.add(r["draft_id"])
            if r.get("request_id"):
                ids.add(r["request_id"])
    skip = {"ts", "level", "logger", "event", "request_id", "draft_id", "client", "prompt_version", "sample_id"}
    for r in records:
        if r.get("request_id") in ids or r.get("draft_id") in ids:
            fields = " ".join(f"{k}={v}" for k, v in r.items() if k not in skip and k != "exc")
            print(f"{str(r.get('ts'))[11:23]} {r.get('level'):<7} {r.get('event'):<18} {fields}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    parser.add_argument("--trace", metavar="ID", help="лише записи одного запиту: request_id або draft_id")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)
    if args.trace:
        trace(records, args.trace)
        return 0

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        SECTIONS[name](records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
