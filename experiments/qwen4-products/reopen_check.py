"""Independently check visible data across a local Chrome process restart."""

import argparse
from pathlib import Path

import audit
import audit_handoff
import measured
import patch_plan as plan
import tasks
from request_times import nanos

check = plan.check
FOLDER = audit.FOLDER.parent
POINTS = {"product": 17, "handoff": 20, "file": 22, "patch": 22}
STOCK = [
    ["양말", 1, 8, 2400, 7],
    ["냅킨", 20, 19, 350, 6],
    ["사각 컵", 0, 1, 910, 50],
    ["빨대", 40, 40, 399, 12],
    ["포장 상자", 6, 22, 850, 5],
    ["리본", 3, 14, 350, 4],
    ["주문서", 5, 12, 45, 1],
]
PAYMENTS = [
    1,
    2,
    101,
    10000,
    429,
    12530,
    8813,
    499,
    7,
    3,
    5480,
    3001,
    2301,
    815,
    1499,
    8180,
    7777,
    509,
    2,
    13379,
    19991,
]


def cases(products, updates):
    timed = measured.source_rows(products)
    for i, key in enumerate(("native", "bf16")):
        old = plan.read(products / key / "run.json")
        new = plan.read(updates / key / "run.json")
        records = audit_handoff.repeat(products, key, old, new["replay"])["timings"]
        for n in (2, 3):
            r = next(z for z in records if z["case"] == "bench" and z["turn"] == n)
            _name, count, secs, same = timed[i * 2 + n - 2]
            check(
                same and secs == nanos(r["original_ns"]) and count == r["tokens"],
                "Unmatched repeat",
            )
            # Distinct labels ensure a text lookup cannot also find the initial row.
            timed.append(
                [
                    f"재실행 {'원본' if not i else 'KREW'} {n}",
                    count,
                    nanos(r["repeated_ns"]),
                    same,
                ]
            )
    trip = []
    for payer in "ABC":
        for group in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
            i = len(trip)
            trip.append([f"거래 {i + 1:02d}", payer, PAYMENTS[i], group])
    return {"bench": timed, "trip": trip, "stock": [r.copy() for r in STOCK]}


def allocation(rows):
    # Pay the remainder in alphabetical order. Split each bill on its own.
    v = dict.fromkeys("ABC", 0)
    for _, payer, n, group in rows:
        v[payer] += n
        for i, person in enumerate(group):
            v[person] -= (n + len(group) - 1 - i) // len(group)
    check(sum(v.values()) == 0, "Invalid book")
    return [sum(r[2] for r in rows), *v.values()]


def supply(row):
    _, now, target, unit, pack = row
    count = max(0, -((now - target) // pack)) * pack
    return [now, count, count * unit]


def data_after(case, rows, phase):
    rows = [r.copy() for r in rows]
    if case == "stock" and phase != "initial":
        for k in (2, 5):
            rows[k][1] += supply(rows[k])[1]
    if phase == "changed":
        del rows[1]
    return rows


def expected(case, rows):
    if case == "bench":
        # The deliberately selected reference is the third input (KREW, first edit).
        return measured.expected(
            rows, next(r for r in rows if r[0] == "KREW BF16 기능 추가")
        )
    result = {"entries": [r[0] for r in rows]}
    if case == "trip":
        result["balance"] = allocation(rows)
    else:
        orders = [supply(r) for r in rows]
        result.update(rows=orders, count=len(orders), total=sum(r[-1] for r in orders))
    return result


def candidates(root, part):
    products, updates, patches = [
        root / k for k in ("products", "product-updates", "product-patches")
    ]
    summary = plan.read(
        (products if part == "product" else updates if part == "handoff" else patches)
        / "summary.json"
    )
    for arm in plan.PROFILES:
        for case in tasks.CASES:
            if part == "product":
                row = summary["arms"][arm]["cases"][case][-1]
                ok = row["accepted"]
                h = products / arm / case / f"r{row['turn']}"
                digest = row["document"]
            elif part == "handoff":
                row = summary["arms"][arm]["cases"][case]["quality"]
                ok = row["all_pass"]
                h = updates / arm / case
                digest = row["document"]
            else:
                if case == "trip":
                    continue
                row = summary[arm][part]["cases"][case]
                ok = row["quality"]["accepted"]
                digest = row["document"]
                h = patches / arm / case / part
            if ok:
                p = h / "browser/product.html.txt"
                raw = p.read_bytes()
                check(
                    tasks.digest(raw) == digest
                    and tasks.extract(raw.decode()) == raw.decode(),
                    "File differs from assessment",
                )
                yield f"{arm}/{case}", case, p.relative_to(root).as_posix(), digest


PHASES = ("initial", "saved", "restart", "changed")


def assess(case, rows, record):
    history = record["views"]
    check(
        record["processes"] in (1, 2)
        and record["chrome"]
        and all(w in PHASES for w in history)
        and list(history) == list(PHASES[: len(history)]),
        "Invalid session order",
    )
    check(record["processes"] == 2 or len(history) <= 2, "Missing restart")
    for k, view in history.items():
        if view != expected(case, data_after(case, rows, k)):
            return k + "-values"
    if record["failure"] is not None:
        check(
            record["failure"] and record["stage"] in (*PHASES, "close"),
            "Missing failure stage",
        )
        return record["stage"] + "-" + record["failure"]
    check(
        record["processes"] == 2
        and list(history) == list(PHASES)
        and record["stage"] == "close",
        "Missing evidence",
    )
    return None


def validate(root, part, result):
    data = cases(root / "products", root / "product-updates")
    records = result["records"]
    check(
        result["inputs"] == data
        and result["points"] == POINTS[part]
        and result["part"] == part,
        "Changed inputs",
    )
    seen = []
    for key, case, link, sha in candidates(root, part):
        r = records[key]
        check([r["path"], r["sha256"]] == [link, sha], "Missing file")
        verdict = assess(case, data[case], r["run"])
        check(r["issue"] == verdict, "Changed result")
        seen.append(key)
    check(sorted(seen) == sorted(records), "Unaccounted application")
    print(
        part,
        len(seen),
        "checked,",
        sum(r["issue"] is None for r in records.values()),
        "reopened and edited",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=FOLDER)
    p.add_argument("--run", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or args.root / "product-reopen"
    if args.run:
        from reopen_chrome import run

        out.mkdir(parents=True, exist_ok=False)
        run(args.root, out)
    for k in POINTS:
        validate(args.root, k, plan.read(out / (k + ".json")))
