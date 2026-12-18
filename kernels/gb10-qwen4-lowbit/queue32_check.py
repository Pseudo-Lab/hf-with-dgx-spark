"""Fix the W3 FIFO settings using separate ABBA runs and remeasure the combination."""

import argparse
import json
from pathlib import Path

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import retrieval_check
import search_check
import state_roll_check as state
import tile_roll_check as tile
import w3_routes_check as ab

OUT = state.OUT.parent / "queue32"
SOURCES = state.SOURCES | {"generate.py", "queue32_check.py", "queue32_run.py"}
BASE = {"panels": "base", "state": None}
PROFILES = ("base", "planar", "paired", "both")


def options(p):
    state.options(p)
    p.add_argument("--tiles", type=Path, default=tile.OUT)
    p.add_argument("--attention", type=Path, default=tile.OUT.parent / "paired-panel")
    p.add_argument("--recurrent", type=Path, default=state.OUT)


def select(tiles, attention, recurrent):
    # Only enable a change if both adjacent pairs favored it. Interactions
    # are possible, so confirm against an untouched launch in the same run.
    enabled = []
    for result in (tiles, attention, recurrent):
        ev.check(len(result["pairs"]) == 2, "Missing a crossover pair")
        enabled.append(min(result["pairs"]) > 1.0)
    return {
        "panels": PROFILES[int(enabled[0]) + 2 * int(enabled[1])],
        "state": recurrent["selected"] if enabled[2] else None,
    }


def inputs(a):
    source = state.inputs(a)
    (refs, prior, samples, policy), table, _ = source
    ev.check(
        policy == {"up": "p8", "down": "p8"}, "Unexpected winner of the expert sweep"
    )
    data = [
        ev.read(folder / "result.json")
        for folder in (a.tiles, a.attention, a.recurrent)
    ]
    selected = select(
        tile.audit(data[0], source[0], a.git),
        tile.audit(data[1], source[0], a.git, paired=True),
        state.audit(data[2], source, a.git),
    )
    hashes = [d["verified"] for d in (prior, samples, table, *data)]
    ev.check(selected != BASE, "No change won both pairs")
    return refs, prior, hashes, {ab.BASE: BASE, ab.TUNED: selected}


def kernels(profile):
    name = profile["panels"]
    ev.check(name in PROFILES, "Unknown operator")
    planar = name in ("planar", "both")
    paired = name in ("paired", "both")
    return {"up": "p8", "down": "p8"} if planar else tile.profile.DEFAULT, paired


def arm(v, profile):
    policy, paired = kernels(profile)
    counts, total = state.sizes(profile["state"] or state.sweep.BASE)
    ev.check(
        v["calls"] == state.panels.names(tile.layout(policy), paired)
        and v["attention_grid"] == state.panels.launches(paired)
        and v["expert_grid"] == tile.launches(policy)
        and v["delta_grid"] == counts
        and v["extra_bytes"] == total
        and v["state"] == profile["state"]
        and state.sweep.valid(v["setup_ns"]),
        "Incorrect combined graph",
    )


def audit(d, source, git):
    refs, prior, hashes, profiles = source
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["status"] == hashes
        and d["profiles"] == profiles
        and d["cache"] == refs[3]
        and d["settings"] == ab.local.settings(wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and state.sweep.valid(d["peak"])
        and d["peak"] >= prior["prefill_bytes"]
        and d["width"] == wide.WIDTH
        and d["group"] == queue.GROUP
        and d["panels"] == queue.PANELS
        and d["limit"] == wide.LIMIT
        and set(d["arms"]) == set(ab.ORDER),
        "Missing source, changed selection or wrong configuration",
    )
    gold = ab.expected(None, prior, 32)
    for tag, v in d["arms"].items():
        arm(v, profiles[tag])
        for row, proof in zip(gold, v["proofs"], strict=True):
            ab.proof(row, proof, 32)
    for trial, tag in zip(d["runs"], ab.ORDER, strict=True):
        ev.check(trial["layout"] == tag, "Wrong repetition order")
        for row, proof, timed in zip(
            gold, d["arms"][tag]["proofs"], trial["waves"], strict=True
        ):
            ab.timing(row, proof, timed, 32)
    count = sum(x["tokens"] for row in gold for x in row)
    ev.check(count == 65536, "Missing a token from the 128 requests")
    result = ab.summary(d["runs"], count)
    for tag in (ab.BASE, ab.TUNED):
        result[tag].update(tile.ready([r for r in d["runs"] if r["layout"] == tag]))
    result["profiles"] = profiles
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
    ev.check(result == ev.read(path), "Stale FIFO summary")
    print(result)


if __name__ == "__main__":
    main()
