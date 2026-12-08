import json
import sys


def is_infra(check):
    d = check.get("detail") or ""
    return "збій перевірки" in d or "відповіді немає" in d


def split(path, skip=()):
    run = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in run["results"]:
        bad = [c for c in r["checks"] if not c["passed"] and c["name"] not in skip]
        row = out.setdefault(r["id"], {"kind": r["kind"], "real": 0, "infra": 0, "n": 0})
        row["n"] += 1
        if bad and all(is_infra(c) for c in bad):
            row["infra"] += 1
        elif bad:
            row["real"] += 1
    return run["meta"]["label"], out


def main():
    skip = ("judge",) if "--no-judge" in sys.argv else ()
    runs = [split(p, skip) for p in sys.argv[1:] if not p.startswith("--")]
    ids = list(runs[0][1])
    print("приклад  вид           " + "  ".join(f"{label[:22]:>22}" for label, _ in runs))
    for cid in ids:
        cells = []
        for _, rows in runs:
            r = rows.get(cid)
            cells.append(f"{'—' if r is None else str(r['real']) + ' справжн., ' + str(r['infra']) + ' збій':>22}")
        if any(r.get(cid) and (r[cid]["real"] or r[cid]["infra"]) for _, r in runs):
            print(f"{cid:<8} {runs[0][1][cid]['kind']:<13} " + "  ".join(cells))
    for label, rows in runs:
        real = sum(r["real"] for r in rows.values())
        infra = sum(r["infra"] for r in rows.values())
        clean = sum(1 for r in rows.values() if r["real"] == 0)
        print(f"{label}: справжніх провалів {real}, збоїв інфраструктури {infra}, прикладів без справжніх провалів {clean}/{len(rows)}")


if __name__ == "__main__":
    main()
