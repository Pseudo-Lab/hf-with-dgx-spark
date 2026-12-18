"""Check CUDA costs and paired tile sweeps on GB10, with no checkpoint or GPU."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import retrieval_check
import search_check

STARTS = (0, 96)
STEPS = 16
OUT = wide.OUT.parent / "tile-profile"
SOURCES = wide.SOURCES | {
    "gpuwerk32_run.py",
    "kernel_time.py",
    "tile_profile_check.py",
    "tile_profile_run.py",
}
KINDS = {"c": "w3", "p": "w3_planar", "r": "w3_roll", "f": "w3_roll_fp32"}
VARIANTS = [f"{kind}{n}" for n in (2, 4, 8, 16) for kind in KINDS]
DEFAULT = {"up": "c4", "down": "c8"}


def order(start, side):
    # Every variant occupies every position exactly once. Alternate direction.
    result = []
    for j in range(len(VARIANTS)):
        offset = (j + side + 3 * STARTS.index(start)) % len(VARIANTS)
        seq = VARIANTS[offset:] + VARIANTS[:offset]
        result.extend(seq[::-1] if side ^ STARTS.index(start) else seq)
    return result


def histogram(raw):
    ev.check(len(raw) == 256, "Require 256 routes")
    tally = [0] * 33
    routed = set()
    slots = []
    for j, row in enumerate(raw):
        ev.check(
            len(row) == 33 and all(type(i) is int for i in row), "Invalid route table"
        )
        e, *dest = row
        ids = [i for i in dest if i >= 0]
        ev.check(dest == sorted(ids) + [-1] * (32 - len(ids)), "Missing route prefix")
        if e < 0:
            ev.check(e == -1 and not ids, "Bad inactive route")
        else:
            ev.check(
                0 <= e < 256
                and e not in routed
                and ids
                and ids[0] == j
                and len({z // 8 for z in ids}) == len(ids),
                "Expert duplication or wrong leader",
            )
            routed.add(e)
            slots.extend(ids)
        tally[len(ids)] += 1
    ev.check(sorted(slots) == list(range(256)), "Wrong route coverage")
    return tally


def integer(x):
    return type(x) is int and x > 0


def kernels(rec):
    costs = rec["by_name"]
    ev.check(
        all(
            re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,94}", k)
            and integer(n)
            and type(ns) is int
            and ns >= 0
            for k, (n, ns) in costs.items()
        )
        and sum(n for n, _ in costs.values()) == rec["calls"]
        and sum(ns for _, ns in costs.values()) == rec["kernel_ns"] > 0,
        "Broken CUDA profile",
    )
    for side in ("up", "down"):
        n, t = costs["w3_tiles_" + side]
        ev.check(n == 40 * STEPS and integer(t), "Missing expert projections")

    def share(pred):
        return sum(v for k, (_, v) in costs.items() if pred(k)) / rec["kernel_ns"]

    return {
        "ms_per_step": rec["kernel_ns"] / STEPS / 1e6,
        "up": share(lambda k: k == "w3_tiles_up"),
        "down": share(lambda k: k == "w3_tiles_down"),
        "attention_projection": share(lambda k: "panel_i8_" in k),
        "mixer": share(lambda k: k.startswith("mixer_i8_")),
    }


def trial(d, start, index):
    ev.sha(d["expected"])
    ev.check(
        d["order"] == order(start, index)
        and len(d["ns"]) == len(d["order"])
        and all(integer(x) for x in d["ns"])
        and d["results"] == dict.fromkeys(VARIANTS, d["expected"]),
        "Missing comparison or unequal BF16 output",
    )
    return {
        k: median(v for v, tag in zip(d["ns"], d["order"], strict=True) if tag == k)
        / 1e6
        for k in VARIANTS
    }


def distribution(rows):
    ev.check(len(rows) == 40, "Missing layers")
    total = [0] * 33
    for row in rows:
        ev.sha(row["plan"])
        counts = row["histogram"]
        ev.check(
            len(counts) == 33
            and all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) == 256
            and sum(n * i for i, n in enumerate(counts)) == 256,
            "Invalid job size",
        )
        total = [a + b for a, b in zip(total, counts, strict=True)]
    return {
        "jobs": sum(total[1:]),
        "histogram": total,
        "single": total[1],
        "multi_fragment": sum(total[9:]),
    }


def audit(d, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    wide.inputs(d["inputs"])
    ev.check(
        d["calls"] == wide.launches()
        and d["steps"] == STEPS
        and integer(d["peak"])
        and [r["start"] for r in d["samples"]] == list(STARTS)
        and d["source"] == refs[3],
        "Changed graph, prompts or checkpoint",
    )
    out = []
    for z in d["samples"]:
        start = z["start"]
        ev.check(
            z["serial"] == z["proof"]
            and len(z["serial"]) == 32
            and z["schedule"] == [[i, 0, STEPS] for i in range(32)],
            "Different logits, state or schedule",
        )
        for j, p in enumerate(z["serial"], start):
            ev.check(p["tokens"] == STEPS + 1 and p["eos"] is False, "Different probe")
            for k in ("logits", "output"):
                ev.sha(p[k])
            ev.cache_size(p["cache"], d["inputs"][j]["length"] + STEPS)
        result = {"cuda": kernels(z["cuda"]), "routes": distribution(z["layers"])}
        for i, side in enumerate(DEFAULT):
            result[side] = trial(z[side], start, i)
        out.append(result)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    wide.options(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    a = p.parse_args()
    rec = ev.read(a.folder / "result.json")
    stats = audit(rec, queue.references(a, wide.PROFILE), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == stats, "Changed tile timing")
    print("Verified", len(stats), "32-slot Qwen4 profiles")


if __name__ == "__main__":
    main()
