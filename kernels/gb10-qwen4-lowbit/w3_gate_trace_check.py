"""Recompute paired gate costs over the actual per-token W3 verification trace."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import evidence as ev
import narrow_experts_check as prior
import retrieval_check
import search_check
from evidence import check

OUT = prior.OUT.with_name("w3-gate-trace")
SOURCE = prior.SOURCES | {"w3_gate_trace_run.py", "w3_gate_trace_check.py"}
LAYERS = 40
MODES = {"split": None} | {
    m + str(w): (m, w) for m in ("serial", "shared", "twin") for w in (2, 4, 8)
}
LENGTH = 8
WIDTHS = prior.WIDTHS


def expected(mode):
    name = "up" if mode == "split" else "gate_" + MODES[mode][0]
    return {
        "gather_vectors": LAYERS,
        "w3_narrow_" + name: LAYERS,
        "w3_narrow_down": LAYERS,
    }


def order(idx):
    # A different starting implementation and direction at each replay.
    keys = list(MODES)
    i = idx % len(keys)
    row = keys[i:] + keys[:i]
    if idx // len(keys) % 2:
        row.reverse()
    return row + row[::-1]


def config():
    return {
        "target": prior.base.policy(),
        "replay": prior.REPLAY,
        "keys": list(prior.CASES),
        "widths": list(WIDTHS),
        "modes": {k: list(v) if v else None for k, v in MODES.items()},
        "layers": LAYERS,
        "warmup": 3,
        "directions": 2,
    }


def parse(data, labels, events):
    rows = []
    offset = 0
    ids = set()
    check(set(data) == set(prior.CASES), "Missing trace")
    for key in prior.CASES:
        widths = events[key]["widths"]
        obs = Counter()
        for item in data[key]:
            n = item["width"]
            check(type(n) is int and n in WIDTHS, "Invalid width")
            obs[str(n)] += 1
            end = offset + n * LAYERS * LENGTH
            raw = labels[offset:end]
            check(
                len(raw) == end - offset
                and hashlib.sha256(raw).hexdigest() == item["routes"],
                "Changed routes",
            )
            offset = end
            check(
                all(
                    len(set(raw[i : i + LENGTH])) == LENGTH
                    for i in range(0, len(raw), LENGTH)
                ),
                "Duplicate expert",
            )
            unique = sum(
                len(set(raw[i : i + n * LENGTH]))
                for i in range(0, len(raw), n * LENGTH)
            )
            check(item["entries"] == unique, "Incorrect number of unique experts")
            for field in ("activation", "mid", "down"):
                ev.sha(item[field])
            check(item["matched"] == list(MODES), "Missing gate comparison")
            check(item["activation"] not in ids, "Repeated activation block")
            ids.add(item["activation"])
            plan = order(len(rows))
            check(item["order"] == plan, "Unexpected execution order")
            elapsed = item["ms"]
            check(
                len(elapsed) == len(plan)
                and all(ev.finite(x) and 0 < x < 2000 for x in elapsed),
                "Changed clock",
            )
            times = {
                k: 0.5 * (elapsed[i] + elapsed[-1 - i])
                for i, k in enumerate(plan[: len(MODES)])
            }
            rows.append((key, n, unique, times))
        check(
            dict(obs) == {k: v[0] for k, v in widths.items()}, "Incorrect call counts"
        )
    check(offset == len(labels), "Unexpected route suffix")
    return rows


def stats(rows):
    times = {m: sum(row[3][m] for row in rows) for m in MODES}
    changes = {}
    for m in MODES:
        paired = [v["split"] / v[m] for _, _, _, v in rows]
        changes[m] = {
            "speed": times["split"] / times[m],
            "wins": sum(x > 1 for x in paired),
            "median": median(paired),
        }
    return {
        "blocks": len(rows),
        "rows": sum(r[1] for r in rows),
        "experts": sum(r[2] for r in rows),
        "ms": times,
        "comparisons": changes,
        "fastest": min(times, key=times.get),
    }


def summarize(rows):
    widths = {str(n): stats([r for r in rows if r[1] == n]) for n in WIDTHS}
    overall = stats(rows)
    elements = overall["rows"] * LAYERS * LENGTH
    chosen = {k: v["fastest"] for k, v in widths.items()}
    selected = sum(v["ms"][chosen[k]] for k, v in widths.items())
    return {
        "all": overall,
        "widths": widths,
        "by_case": {k: stats([r for r in rows if r[0] == k]) for k in prior.CASES},
        "observed_best": {
            "per_width": chosen,
            "ms": selected,
            "speed": overall["ms"]["split"] / selected,
        },
        "bf16_per_mode": {"mid": elements * 512, "down": elements * 2048},
    }


def audit(d, labels, root, git):
    _, mtp = prior.prior.control(root, git)
    reference, source, _ = prior.base.quality.target(root, prior.base.PROFILE, git)
    retrieval_check.provenance(d, reference, SOURCE, git, builds=search_check.BUILDS)
    proof, events = prior.controls(mtp)
    check(
        d["source"] == source
        and d["anchor"] == mtp["verified"]
        and d["fixtures"] == mtp["fixtures"]
        and d["config"] == config()
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30
        and len({k["kernel"]["commit"] for k in d["build"].values()}) == 1,
        "Different model or build",
    )
    check(
        d["proof"] == proof
        and d["events"] == events
        and d["capture"] == {str(n): prior.capture("narrow", n) for n in WIDTHS},
        "Changed full-model capture, logits, cache or IDs",
    )
    check(
        d["graphs"] == {str(n): {m: expected(m) for m in MODES} for n in WIDTHS},
        "Changed gate replay",
    )
    rows = parse(d["trace"], labels, events)
    return summarize(rows)


def verify(folder, root, git, *, write=False):
    out = audit(
        ev.read(folder / "measure.json"),
        (folder / "routes.bin").read_bytes(),
        root,
        git,
    )
    f = folder / "summary.json"
    if write:
        with f.open("x") as w:
            json.dump(out, w, indent=2, allow_nan=False)
            w.write("\n")
    check(out == ev.read(f), "Changed replay summary")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = verify(a.folder, a.inputs, a.git, write=a.write)
    print(data["all"])
