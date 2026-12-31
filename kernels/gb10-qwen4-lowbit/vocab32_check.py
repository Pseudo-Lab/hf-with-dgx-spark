"""Factor the 32-request vocabulary projection and the state write period."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import queue32_check as preset
import retrieval_check
import search_check

SOURCES = preset.SOURCES | {"vocab32_check.py", "vocab32_run.py"}
OUT = wide.OUT.parent / "vocab32"
N = wide.WIDTH
LIMIT = wide.LIMIT
ORDER = ("p4", "p8", "p8-wide", "p4-wide")
TRIALS = ORDER + ORDER[::-1]
COMPARISONS = (
    ("p4", "p4-wide"),
    ("p8", "p8-wide"),
    ("p4", "p8"),
    ("p4-wide", "p8-wide"),
    ("p4", "p8-wide"),
)
HEADS = ("project4_k2048_d16x4", "vocab4_d32")
MICRO = (0, 1, 1, 0) * 8
REPLAY = 8


def positive(v):
    return type(v) is int and v > 0


def options(p):
    wide.options(p)
    p.add_argument("--wide", type=Path, default=wide.OUT)


def inputs(a):
    refs = queue.references(a, wide.PROFILE)
    prior = ev.read(a.wide / "w3.json")
    wide.audit(prior, refs, a.git)
    return refs, prior


def settings(tag):
    ev.check(tag in ORDER, "Unknown arm")
    return {
        "panels": "both",
        "state": tag[:2] + "w16",
        "rust_vocab32": tag.endswith("-wide"),
    }


def arm(
    v,
    profile,
    *,
    vector=False,
    tiles=False,
    mixed=False,
    column=False,
    pack_exponents=False,
):
    policy, paired = preset.kernels(profile)
    if tiles:
        policy = dict.fromkeys(("up", "down"), "col4" if column else "v4")
    ev.check(not column or tiles, "Missing vector tiles for FP16 operands")
    period = int(profile["state"][1])
    delta = "batch_delta16" + ("_l8" if period == 8 else "")
    ev.check(not pack_exponents or vector, "Expected vector state")
    if vector:
        ev.check(period == 8, "Wrong vector period")
        delta = "batch_delta16_e8" if pack_exponents else "batch_delta16_v8"
    grid = (
        [[HEADS[1], 320, 97, 32]]
        if profile["rust_vocab32"]
        else [[HEADS[0], 80, 97, 128]] * 2
    )
    ev.check(
        v["calls"]
        == preset.state.panels.names(preset.tile.layout(policy), paired, mixed=mixed)
        and v["attention_grid"] == preset.state.panels.launches(paired, mixed=mixed)
        and v["expert_grid"] == preset.tile.launches(policy)
        and v["delta_grid"] == {delta: 120}
        and v["extra_bytes"] == 4 + (period - 1) * N * 30 * 32 * 260 * 4
        and v["vocab_grid"] == grid
        and v["profile"] == profile
        and positive(v["setup_ns"]),
        "Wrong vocabulary, projections or state plan",
    )


def projection(d, *, labels=("d16_ms", "d32_ms")):
    ev.check(
        d["replays"] == REPLAY and d["elements"] == N * ev.V and d["old"] == d["new"],
        "Projection output changed",
    )
    for k in ("input", "old", "new"):
        ev.sha(d[k])
    times = [[], []]
    for (label, ns), wanted in zip(d["events"], MICRO, strict=True):
        ev.check(
            type(label) is int and label == wanted and positive(ns), "Bad CUDA sample"
        )
        times[label].append(ns / REPLAY / 1e6)
    a, b = map(median, times)
    return {labels[0]: a, labels[1]: b, "speedup": a / b}


def proof(rows, got):
    preset.ab.proof(rows, got, N)
    ev.check(
        len(rows) == N
        and got["heads"] == 4
        and got["schedule"] == [[i, 0, LIMIT - 1] for i in range(N)],
        "Changed prefill or release schedule",
    )


def timing(rows, run):
    elapsed = run["ns"]
    ev.check(
        positive(elapsed) and run["steps"] == LIMIT - 1 and len(rows) == N,
        "Missing timed steps",
    )
    prev = 0
    for j, (e, expected) in enumerate(zip(run["events"], rows, strict=True)):
        start, first, end, slot, a, b, tokens = [
            e[k]
            for k in (
                "start_ns",
                "first_ns",
                "last_ns",
                "slot",
                "first_step",
                "last_step",
                "tokens",
            )
        ]
        ev.check(
            all(type(v) is int for v in (start, first, end, slot, a, b, tokens))
            and prev < start <= first < end <= elapsed
            and (slot, a, b) == (j, 0, LIMIT - 1)
            and tokens == LIMIT == expected["tokens"]
            and e["output"] == expected["output"],
            "Changed timed output or queue schedule",
        )
        prev = start


def summary(runs):
    times = {k: [] for k in ORDER}
    first = {k: [] for k in ORDER}
    for v, tag in zip(runs, TRIALS, strict=True):
        ev.check(
            v["layout"] == tag and positive(v["ns"]),
            "Changed crossover order or elapsed time",
        )
        times[tag].append(v["ns"])
        first[tag].append(min(e["first_ns"] for e in v["events"]))
    count = N * LIMIT
    result = {"tokens": count, "logits": count * ev.V}
    for tag in ORDER:
        result[tag] = {
            "ns": times[tag],
            "tps": count * 2e9 / sum(times[tag]),
            "first_ms": median(first[tag]) / 1e6,
        }
    for a, b in COMPARISONS:
        result[a + "/" + b] = {
            "speedup": sum(times[a]) / sum(times[b]),
            "pairs": [x / y for x, y in zip(times[a], times[b], strict=True)],
        }
    return result


def audit(d, source, git):
    refs, prior = source
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["status"] == prior["verified"]
        and d["cache"] == refs[3]
        and d["settings"] == preset.ab.local.settings(wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and positive(d["peak"])
        and d["peak"] >= prior["prefill_bytes"]
        and d["width"] == N
        and d["group"] == queue.GROUP
        and d["panels"] == queue.PANELS
        and d["limit"] == LIMIT
        and set(d["arms"]) == set(ORDER),
        "Missing source or invalid runtime",
    )
    rows = prior["runs"][0]["serial"][:N]
    for tag in ORDER:
        v = d["arms"][tag]
        arm(v, settings(tag))
        proof(rows, v["proof"])
    for run in d["runs"]:
        timing(rows, run)
    result = summary(d["runs"])
    result["projection"] = projection(d["projection"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale vocabulary summary")
    print(result)


if __name__ == "__main__":
    main()
