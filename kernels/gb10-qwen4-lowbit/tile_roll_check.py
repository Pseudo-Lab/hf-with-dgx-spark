"""Lock one W3 kernel per projection before the two 64-request replays."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import retrieval_check
import search_check
import tile_profile_check as profile
import w3_routes_check as ab

SOURCES = profile.SOURCES | {
    "w3_routes_check.py",
    "w3_routes_run.py",
    "tile_roll_run.py",
    "tile_roll_check.py",
}
OUT = wide.OUT.parent / "tile-roll"
SIDES = ("up", "down")


def options(p):
    wide.options(p)
    p.add_argument("--wide", type=Path, default=wide.OUT)
    p.add_argument("--profile", type=Path, default=profile.OUT)
    p.add_argument(
        "--paired",
        action="store_true",
        help="Hold W3 fixed and compare signed attention projections",
    )


def sources(paired):
    if paired:
        import paired_panel_check as extra

        return SOURCES | extra.EXTRA
    return SOURCES


def policies(selected, paired):
    return {ab.BASE: selected if paired else profile.DEFAULT, ab.TUNED: selected}


def arms(arm, policy, tag, paired):
    calls = layout(policy)
    if paired:
        import paired_panel_check as extra

        enabled = tag == ab.TUNED
        calls = extra.names(calls, enabled)
        ev.check(
            arm["attention_grid"] == extra.launches(enabled),
            "Wrong attention kernel grid",
        )
    ev.check(
        arm["calls"] == calls
        and arm["expert_grid"] == launches(policy)
        and profile.integer(arm["setup_ns"]),
        "Wrong graph or thread configuration",
    )


def select(samples):
    """Minimize the worse of two median times relative to the default."""
    ev.check(len(samples) == 2, "Both snapshots are required")
    result = {}
    for side in SIDES:
        base = profile.DEFAULT[side]

        def cost(tag, side=side, base=base):
            ratios = [s[side][tag] / s[side][base] for s in samples]
            return (max(ratios), sum(ratios), tag != base, tag)

        best = min(profile.VARIANTS, key=cost)
        result[side] = best
    return result


def inputs(a):
    refs = queue.references(a, wide.PROFILE)
    data = ev.read(a.wide / "w3.json")
    wide.audit(data, refs, a.git)
    samples = ev.read(a.profile / "result.json")
    summary = profile.audit(samples, refs, a.git)
    return refs, data, samples, select(summary)


def config(tag):
    if tag == "col4":
        return "w3_column", 4
    if tag == "v4":
        return "w3_vector", 4
    ev.check(tag in profile.VARIANTS, "Unknown W3 tile")
    return profile.KINDS[tag[0]], int(tag[1:])


def layout(policy):
    kinds = {f"w3_tiles_{s}": config(policy[s])[0] + "_tiles_" + s for s in SIDES}
    return [kinds.get(k, k) for k in wide.launches()]


def launches(policy):
    # Record actual function name, x and y block counts and thread count.
    rows = []
    for side, m in zip(SIDES, (1024, 2048), strict=True):
        kind, w = config(policy[side])
        passes = 2 if kind == "w3_column" and side == "down" else 1
        rows.append([kind + "_tiles_" + side, m // (16 * w * passes), 256, 32 * w])
    return rows * 40


def ready(trials):
    first = []
    gap = []
    for r in trials:
        for run in r["waves"]:
            records = run["events"]
            starts = [0] * 32 + sorted(v["last_ns"] for v in records)[:32]
            for v, t in zip(records, starts, strict=True):
                ev.check(
                    t < v["first_ns"] < v["last_ns"], "Invalid first-token timestamp"
                )
                first.append((v["first_ns"] - t) / 1e6)
                gap.append((v["last_ns"] - v["first_ns"]) / (v["tokens"] - 1) / 1e6)
    return {"median_ready_ms": median(first), "median_interval_ms": median(gap)}


def audit(d, source, git, *, paired=False):
    refs, wide32, samples, selected = source
    retrieval_check.provenance(
        d, refs[0], sources(paired), git, builds=search_check.BUILDS
    )
    ev.check(
        d["status"] == [wide32["verified"], samples["verified"]]
        and d["cache"] == refs[3]
        and d["settings"] == ab.local.settings(wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and profile.integer(d["peak"])
        and d["peak"] >= wide32["prefill_bytes"]
        and d["width"] == wide.WIDTH
        and d["group"] == queue.GROUP
        and d["panels"] == queue.PANELS
        and d["limit"] == wide.LIMIT
        and set(d["arms"]) == {ab.BASE, ab.TUNED}
        and d["profiles"] == policies(selected, paired),
        "Missing controls, changed policy or different model",
    )
    gold = ab.expected(None, wide32, 32)
    for name, arm in d["arms"].items():
        policy = d["profiles"][name]
        arms(arm, policy, name, paired)
        for row, got in zip(gold, arm["proofs"], strict=True):
            ab.proof(row, got, 32)
    for trial, tag in zip(d["runs"], ab.ORDER, strict=True):
        ev.check(trial["layout"] == tag, "Wrong crossover order")
        for row, got, run in zip(
            gold, d["arms"][tag]["proofs"], trial["waves"], strict=True
        ):
            ab.timing(row, got, run, 32)
    count = sum(x["tokens"] for row in gold for x in row)
    ev.check(count == 65536, "Expected the complete GPUwerk workload")
    result = ab.summary(d["runs"], count)
    for tag in (ab.BASE, ab.TUNED):
        result[tag].update(ready([r for r in d["runs"] if r["layout"] == tag]))
    result["profiles"] = d["profiles"]
    if paired:
        import paired_panel_check as extra

        result["projections"] = extra.check(d["projections"], samples)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=None)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = OUT.parent / "paired-panel" if a.paired else OUT
    d = ev.read(a.folder / "result.json")
    report = audit(d, inputs(a), a.git, paired=a.paired)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    ev.check(ev.read(path) == report, "Stale comparison")
    print("Verified two 32-slot launch policies", report)


if __name__ == "__main__":
    main()
