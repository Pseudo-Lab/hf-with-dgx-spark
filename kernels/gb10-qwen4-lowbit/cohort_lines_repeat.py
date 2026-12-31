"""Compare packed CLI runs within target precision without averaging startup rates."""

import argparse
import json
from pathlib import Path

import cohort_lines_check as c

check = c.check
read = c.ev.read
BUILD = "096c2e0c456f472511b3aa9843481bcebd98c494"
TRIALS = ("packed-lines", "packed-lines-first", "packed-lines-second")
WIDTHS = (4, 8)


def align(d, seen, runs):
    check(
        {v["kernel"]["commit"] for v in d["build"].values()} == {BUILD},
        "Changed binary",
    )
    check(d["verified"] not in runs, "Reused trial")
    runs.add(d["verified"])
    identity = c.ev.fingerprint([(b["keys"], b["answers"]) for b in d["batches"]])
    check(
        seen.setdefault(d["profile"], identity) == identity,
        "Changed answer across widths or trials",
    )


def stats(record):
    return {
        field: record[field]
        for field in ("process_s", "generation_s", "setup", "first_s")
    } | {
        "later_s": sum(record["later_s"]),
        "later_eligible_s": sum(
            x for i, x in enumerate(record["later_s"], 1) if c.PLAN[i][0] != "short"
        ),
        "later_fallback_s": sum(
            x for i, x in enumerate(record["later_s"], 1) if c.PLAN[i][0] == "short"
        ),
    }


def compare(rows):
    check(
        len(rows) == 2 and all(set(row) == set(WIDTHS) for row in rows), "Missing pair"
    )
    totals = {record["total"] for row in rows for record in row.values()}
    check(len(totals) == 1, "Changed output length")
    count = len(rows) * totals.pop()
    points = [{k: stats(v) for k, v in row.items()} for row in rows]
    result = {}
    for field in points[0][4]:
        base, grouped = ([p[k][field] for p in points] for k in WIDTHS)
        pair = [x / y for x, y in zip(base, grouped, strict=True)]
        result[field] = {
            "seconds_4": base,
            "seconds_8": grouped,
            "ratios": pair,
            "wins": sum(t > 1 for t in pair),
            "speedup": sum(base) / sum(grouped),
        }
        if field in ("generation_s", "process_s"):
            result[field].update(tps_4=count / sum(base), tps_8=count / sum(grouped))
    return result


def audit(folder, root, git):
    refs = {p: c.controls(root, p, git) for p in c.http.PROFILES}
    seen, runs = {}, set()
    records = {p: [] for p in refs}
    for name in TRIALS:
        where = folder / name
        summary = {}
        for p, (old, *extra) in refs.items():
            row = {}
            for w in WIDTHS:
                k = f"{p}-{w}"
                doc = read(where / (k + ".json"))
                summary[k] = row[w] = c.audit(doc, old, git, packed=w, extra=extra)
                align(doc, seen, runs)
            records[p].append(row)
        check(summary == read(where / "summary.json"), "Changed trial summaries")
    return {
        p: {
            "response_fingerprint": seen[p],
            "per_process_tokens": rows[0][4]["total"],
            "separate": {str(k): stats(v) for k, v in rows[0].items()},
            "paired": compare(rows[1:]),
        }
        for p, rows in records.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=c.OUT.parent)
    parser.add_argument("--inputs", type=Path, default=c.OUT.parent)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    data = audit(args.folder, args.inputs, args.git)
    path = args.folder / "packed-lines-repeat.json"
    if args.write:
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    check(data == read(path), "Changed pooled summary")
    print(data)
