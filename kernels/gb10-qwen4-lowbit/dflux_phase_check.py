"""Reconstruct adjacent CUDA event intervals and operator totals in two decoders."""

import argparse
import json
import re
import statistics
from pathlib import Path

import dflux_check as duo
import evidence as ev
import retrieval_check
import search_check

SOURCES = duo.SOURCES | {
    "dflux_phase_run.py",
    "dflux_phase_check.py",
    "kernel_time.py",
    "kernel_time_check.py",
}
OUT = duo.OUT.parent / "dflux-phases"
ORDER = "ACCA"
SAMPLE = 64
FIELDS = (
    "draft",
    "decision",
    "verify",
    "selection",
    "commit",
    "remember",
    "layers",
    "vocab",
    "after_head",
    "context",
    "shortlist",
)


def phases(rows, events, arm, n=duo.N):
    stats = duo.schedule(events, arm, n)
    ev.check(len(rows) == len(events) and arm in ("A", "C"), "Missing block time")
    width = 11 if arm == "C" else 9
    ev.check(
        all(
            len(row) == width
            and all(type(t) is int and 0 <= t < 10**10 for t in row)
            and row[0] > 0
            and row[2] > 0
            and row[6] > 0
            and row[7] > 0
            and abs(sum(row[6:9]) - row[2]) <= 2000
            and (
                arm == "A"
                or (row[9] > 0 and row[10] > 0 and abs(sum(row[9:]) - row[0]) <= 2000)
            )
            for row in rows
        ),
        "Invalid CUDA event partition",
    )
    total = {k: sum(row[i] for row in rows) for i, k in enumerate(FIELDS[:width])}
    total["span"] = sum(total[k] for k in FIELDS[:6])
    by_width = {}
    for k in sorted({e[0] for e in events}):
        sample = [row for row, e in zip(rows, events, strict=True) if e[0] == k]
        by_width[str(k + 1)] = {
            "blocks": len(sample),
            "median_ns": {
                name: statistics.median(row[i] for row in sample)
                for i, name in enumerate(FIELDS[:width])
            },
            "accepted": sum(m for d, m in events if d == k),
        }
    return {"schedule": stats, "total_ns": total, "by_width": by_width}


def trace(sample, arm):
    duo.schedule(sample["events"], arm, SAMPLE)
    ev.sha(sample["output"])
    names = sample["by_name"]
    ev.check(
        all(
            re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,94}", k)
            and duo.positive(n)
            and type(ns) is int
            and ns >= 0
            for k, (n, ns) in names.items()
        )
        and sample["calls"] == sum(n for n, _ in names.values()) > 500
        and sample["kernel_ns"] == sum(ns for _, ns in names.values()) > 0,
        "Changed CUDA trace",
    )
    return {
        "calls": sample["calls"],
        "kernel_ns": sample["kernel_ns"],
        "top": [
            [k, *names[k]] for k in sorted(names, key=lambda v: (-names[v][1], v))[:15]
        ],
    }


def verify(d, root, p, git):
    ref, ctrl, sha, serial = duo.controls(root, p, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    base = ev.read(root / "dflux" / (p + ".json"))
    duo.verify(base, root, p, git)
    runs = d["runs"]
    ev.check(
        d["profile"] == p
        and d["capacity"] == 2048
        and d["control"] == ev.fingerprint(ctrl)
        and d["serial"] == serial["verified"]
        and d["original"] == base["verified"]
        and d["settings"] == duo.previous.settings(p)
        and d["options"] == duo.previous.options(p)
        and d["cache"] == d["after"] == sha
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and duo.positive(d["peak"])
        and d["order"] == ORDER == "".join(x["arm"] for x in runs)
        and len(runs) == 4
        and d["prompts"] == dict(zip(duo.CASES, duo.previous.IDS, strict=True)),
        "Wrong target, input or comparison order",
    )
    out = {
        "per_block_ms": {},
        "by_case": {},
        "span_pct": {},
        "timed_ns": {},
        "operators": {},
    }
    for i, x in enumerate(runs):
        k = x["arm"]
        duo.check_run(x, ctrl, serial)
        prior = next(r for r in base["runs"] if r["arm"] == k)
        ev.check(
            x["proof"] == prior["proof"]
            and x["draft_bytes"] == prior["draft_bytes"]
            and x["marked"] is (i >= 2)
            and ("records" in x) == (i >= 2)
            and ("code64" in x) == (p == "channel4" and i < 2),
            "Different proposals or target",
        )
        if "code64" in x:
            out["operators"][k] = trace(x["code64"], k)
        elapsed = sum(t["total_ns"] for t in x["timed"].values())
        out["timed_ns"].setdefault(k, []).append(elapsed)
        if i < 2:
            continue
        records = x["records"]
        ev.check(
            set(records) == set(duo.CASES)
            and all(records[c]["timed"] == x["timed"][c] for c in records),
            "Missing cases",
        )
        by_case = {
            c: phases(records[c]["rows"], x["proof"][c]["events"], k) for c in records
        }
        out["by_case"][k] = by_case
        calls = sum(y["schedule"]["blocks"] for y in by_case.values())
        totals = {
            name: sum(y["total_ns"][name] for y in by_case.values())
            for name in next(iter(by_case.values()))["total_ns"]
        }
        ev.check(totals["span"] <= elapsed, "Event span exceeds wall time")
        out["per_block_ms"][k] = {
            field: ns / calls / 1e6 for field, ns in totals.items()
        }
        out["span_pct"][k] = {
            field: 100 * ns / totals["span"] for field, ns in totals.items()
        }
    if p == "channel4":
        ev.check(
            runs[0]["code64"]["output"] == runs[1]["code64"]["output"],
            "Different profiled output",
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    result = {}
    builds = set()
    for p in duo.PROFILES:
        d = ev.read(a.folder / (p + ".json"))
        builds.add(ev.fingerprint(d["build"]))
        result[p] = verify(d, a.inputs, p, a.git)
        print(p, result[p]["per_block_ms"])
    ev.check(len(builds) == 1, "Mixed builds")
    dst = a.folder / "summary.json"
    body = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if a.write:
        dst.write_bytes(body.encode())
    ev.check(dst.read_bytes() == body.encode(), "Changed phase summary")
