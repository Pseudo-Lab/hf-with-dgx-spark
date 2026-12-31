"""Reconstruct the complete isolated-operator table on CPU."""

import argparse
import csv
import io
import re
from itertools import product
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

EXPECTED = {
    "shared": [(w,) for w in (1, 2, 4, 8)],
    "experts": list(product((3, 4, 12), (2, 4, 8), (0, 4, 8))),
    "causal": list(product((2, 3, 4, 6, 8), (128, 1024, 2048))),
    "recurrent": [(d, take) for d in (2, 3, 4, 6, 8) for take in (1, d)],
}
HERE = ev.OUT.parent


def intervals(trial):
    a, b = trial["control_us"], trial["candidate_us"]
    ev.check(
        len(a) == len(b) == 12 and all(ev.finite(x) and x > 0 for x in a + b),
        "Expected twelve finite event pairs",
    )
    ratios = [x / y for x, y in zip(a, b, strict=True)]
    ev.check(trial["speedup"] == median(a) / median(b), "Wrong speedup")
    return [
        median(a),
        median(b),
        trial["speedup"],
        min(ratios),
        median(ratios),
        max(ratios),
        sum(x > 1 for x in ratios),
    ]


def table(data):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "operator",
            "width",
            "bits",
            "shared_routes",
            "total_kv",
            "commit",
            "control_us",
            "candidate_us",
            "speedup",
            "pair_min",
            "pair_median",
            "pair_max",
            "wins_of_12",
        ]
    )
    for op, shapes in EXPECTED.items():
        names = ["/".join(map(str, x)) for x in shapes]
        ev.check(set(names) == data[op].keys(), f"Missing or unexpected {op} case")
        for shape, name in zip(shapes, names, strict=True):
            width = shape[0]
            meta = [""] * 4
            if op == "experts":
                bits, width, count = shape
                meta[:2] = [bits, count]
            elif op == "causal":
                meta[2] = shape[1]
            elif op == "recurrent":
                meta[3] = shape[1]
            stats = intervals(data[op][name])
            writer.writerow([op, width, *meta, *stats])
    return output.getvalue()


def validate(data, reference, git):
    trace_check.environment(data, reference)
    ev.check(data["batch"] == 32 and data["pairs"] == 12, "Wrong protocol")
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed operator record",
    )
    builds = data["build"]
    ev.check(
        builds.keys() == {ev.HERE.name, summarize.ATTN.name},
        "Missing kernel provenance",
    )
    for build in builds.values():
        for key in ("kernel", "kernel-builder"):
            entry = build[key]
            ev.check(
                entry["dirty"] is False
                and re.fullmatch("[0-9a-f]{40}", entry["commit"]),
                "Wrong kernel revision",
            )
    sources = data["sources"]
    ev.check(
        sources.keys()
        == {
            "study.py",
            "record.py",
            "accuracy.py",
            "budgets.py",
            "plans.py",
            "verify_weights.py",
            "experiment.py",
            "quality.py",
            "benchmark_model.py",
            "operators.py",
        },
        "Wrong source list",
    )
    for name, sha in sources.items():
        ev.sha(sha)
        if git:
            path = summarize.SOURCES.get(name, ev.HERE) / name
            rev = builds[ev.HERE.name]["kernel"]["commit"]
            ev.check(summarize.historical(rev, path) == sha, f"Different source {name}")
    return table(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=HERE / "operators.json")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = ev.read(args.path)
    result = validate(data, ev.read(args.records / "reference.json"), args.git)
    dest = args.path.with_suffix(".csv")
    if args.write:
        dest.write_text(result, encoding="utf-8")
    ev.check(dest.read_text(encoding="utf-8") == result, "Stale operator summary")
    print(f"Checked {len(result.splitlines()) - 1} paired GB10 operator cases")
