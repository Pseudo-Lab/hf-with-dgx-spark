"""Check the loopback HTTP response times against exactly the same DGPP prompts and weights."""

import argparse
import itertools
import json
import statistics
import subprocess
from pathlib import Path

import dgpp_slots_check as slots
import evidence as ev
import retrieval_check
import search_check
import spark_http_check as http

PROFILES = (slots.W3, slots.DENSE)
N = slots.N
SOURCE = slots.SOURCE | {
    "spark_http_check.py",
    "dgpp_http_check.py",
    "dgpp_http_run.py",
}
OUT = ev.OUT.parent / "dgpp-http"
SINGLE = 2
WARM = (SINGLE, 0)
ORDER = (SINGLE, 0, 1, SINGLE, SINGLE, 1, 0, SINGLE)


def keys(idx):
    ev.check(type(idx) is int and idx in (0, 1, SINGLE), "Invalid client order")
    return [slots.TARGET] if idx == SINGLE else slots.order(idx)


def reference(root, profile, git):
    ev.check(profile in PROFILES, "Invalid model")
    old = ev.read(root / "dgpp-slots" / (profile + ".json"))
    slots.audit(old, profile, root, git)
    ev.check(
        all(not v["eos"] for v in old["serial"].values()),
        "Requires complete 256-token outputs",
    )
    return old


def response(d, idx, old, *, requests=None):
    tasks = keys(idx)
    wall = d["wall"]
    clients = d["clients"]
    ev.check(
        d["slots"] == tasks
        and type(d["order"]) is int
        and d["order"] == idx
        and http.positive(wall)
        and len(clients) == len(tasks),
        "Invalid clock or cohort",
    )
    if idx == SINGLE:
        ev.check("commits" not in d, "Unexpected schedule")
    else:
        ev.check(
            d["commits"] == old["runs"][idx]["commits"], "Different acceptance schedule"
        )
    for k, c in zip(tasks, clients, strict=True):
        src = old["serial"][k]
        length, h = (slots.REQUESTS if requests is None else requests)[k]
        http.client(c, {"length": length, "ids": h}, src, wall, limit=N)
        ev.check(c["full"] == src["text"], "Wrong decoded text")
    ev.check(
        max(c["start"] for c in clients)
        < min(c["start"] + c["chunks"][0] for c in clients),
        "Staggered cohort",
    )
    first = [c["chunks"][0] / 1e6 for c in clients]
    later = [(b - a) / 1e6 for c in clients for a, b in itertools.pairwise(c["chunks"])]
    return {
        "tps": len(clients) * N * 1e9 / wall,
        "wall_s": wall / 1e9,
        "first_ms": statistics.median(first),
        "p95_first_ms": http.rank(first, 0.95),
        "p95_gap_ms": http.rank(later, 0.95),
        "max_gap_ms": max(later),
        "target_ms": first[tasks.index(slots.TARGET)],
    }


def summarize(rows):
    first = [x["chunks"][0] / 1e6 for r in rows for x in r["clients"]]
    gaps = [
        (b - a) / 1e6
        for r in rows
        for x in r["clients"]
        for a, b in itertools.pairwise(x["chunks"])
    ]
    walls = [r["wall"] for r in rows]
    size = len(rows[0]["clients"]) * N
    return {
        "tok_s": size * len(rows) * 1e9 / sum(walls),
        "rates": [size * 1e9 / t for t in walls],
        "median_tok_s": statistics.median(size * 1e9 / t for t in walls),
        "median_first_ms": statistics.median(first),
        "p95_first_ms": http.rank(first, 0.95),
        "median_target_ms": statistics.median(
            r["clients"][r["slots"].index(slots.TARGET)]["chunks"][0] / 1e6
            for r in rows
        ),
        "p95_gap_ms": http.rank(gaps, 0.95),
        "max_gap_ms": max(gaps),
    }


def provenance(d, old, git):
    retrieval_check.provenance(d, old, SOURCE, git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == old["config"]
        and d["graph"] == old["graph"]
        and d["profile"] == old["profile"]
        and d["parent"] == old["verified"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30,
        "Mismatch with in-process run",
    )
    for k, v in old["sources"].items():
        ev.check(d["sources"][k] == v, "Changed runner dependency")
    for name, v in old["build"].items():
        ev.check(
            d["build"][name]["kernel-builder"] == v["kernel-builder"], "Changed builder"
        )

    def rev(z):
        items = {s["kernel"]["commit"] for s in z["build"].values()}
        ev.check(len(items) == 1, "Mixed builds")
        return next(iter(items))

    if git:
        names = subprocess.check_output(
            [
                "git",
                "diff",
                "--no-renames",
                "--name-only",
                "--relative",
                rev(old),
                rev(d),
                "--",
                ".",
            ],
            text=True,
            cwd=ev.HERE.parent,
        ).splitlines()
        ev.check(
            set(names)
            == {
                ev.HERE.name + "/" + f
                for f in (
                    "dgpp_http_check.py",
                    "dgpp_http_run.py",
                    "test_dgpp_http.py",
                    "spark_http_check.py",
                )
            },
            "Unrelated kernel changes",
        )


def audit(d, old, git):
    provenance(d, old, git)
    ev.check(
        d["c1"] == ev.fingerprint(old["serial"][slots.TARGET])
        and d["checked"] == [ev.fingerprint(item) for item in old["runs"]],
        "Unexpected logits, IDs or cache",
    )
    rows = d["requests"]
    for idx, sample in zip(WARM + ORDER, rows, strict=True):
        response(sample, idx, old)
    runs = rows[len(WARM) :]
    one = [row for row in runs if row["order"] == SINGLE]
    eight = [row for row in runs if row["order"] != SINGLE]
    base = slots.timing(old["timings"], old["serial"], old["runs"])
    a, b = summarize(one), summarize(eight)
    old_times = base["seconds"]
    pairs = [u * 1e9 / r["wall"] for u, r in zip(old_times, eight, strict=True)]
    return {
        "parent": d["parent"],
        "record": d["verified"],
        "c1": a,
        "c8": b,
        "c8_to_c1": b["tok_s"] / a["tok_s"],
        "in_process": base["tokens_per_s"],
        "http_to_inproc": b["tok_s"] / base["tokens_per_s"],
        "pairs": pairs,
        "peak": d["peak"],
        "verified_tokens": (1 + 2 * slots.WIDTH) * N,
        "requests": len(one) + slots.WIDTH * len(eight),
        "tokens": (len(one) + slots.WIDTH * len(eight)) * N,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = {}
    for k in PROFILES:
        row = ev.read(a.folder / (k + ".json"))
        results[k] = audit(row, reference(a.inputs, k, a.git), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == results, "Stale summary")
    print({k: (v["c1"]["tok_s"], v["c8"]["tok_s"]) for k, v in results.items()})
