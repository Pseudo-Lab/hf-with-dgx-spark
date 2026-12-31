"""Recompute the exact single-row Qwen4 shortlist and paired model timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import short_mixer_check as common

OUT = ev.OUT.parent / "draft-index"
PROFILES = ("channel4", "lossless-plus")
SEED = 32744
PREFIXES = (None, 65536, 32768, 16384, 8192)
SAMPLES = 8
CASES = 32
TIMERS = ("score", "tile", "torch", "select", "base", "indices", "both")
ORDER = ("base", "indices", "both", "both", "indices", "base")
COLD = 48 * 1024**2
SOURCES = common.SOURCES | {
    "draft_index_run.py",
    "draft_index_check.py",
    "compact_mtp_run.py",
    "oracle.py",
}


def schedule(replays):
    ev.check(type(replays) is int and replays in (1, 12), "Unknown replay count")
    for step in range(4 if replays == 1 else 2):
        for i in range(len(TIMERS)):
            items = TIMERS[i:] + TIMERS[:i]
            for arm in items + items[::-1]:
                yield arm, 5 + (step + i) % 3


def measurements(rows, replays):
    result = {k: [] for k in TIMERS}
    for (key, sample, us), (expected, n) in zip(rows, schedule(replays), strict=True):
        ev.check(
            key == expected
            and type(sample) is int
            and sample == n
            and ev.finite(us)
            and us > 0,
            "Changed sample, timer or order",
        )
        result[key].append(us)
    return {k: median(v) for k, v in result.items()}


def same(values, n):
    ev.check(
        len(values) == n and len(set(values)) == 1,
        "Different arithmetic or index order",
    )
    ev.sha(values[0])


def component(row, prefix):
    layout = common.source.layout(prefix)
    m = layout["rows"]
    ev.check(
        row["prefix"] == prefix
        and row["rows"] == m
        and row["map"] == layout["map_sha256"]
        and row["bytes"] == layout["projection_bytes"]
        and row["flush_bytes"] == 4 * COLD,
        "Unexpected size or vocabulary mapping",
    )
    for tag in ("weights", "activations"):
        ev.sha(row[tag])
    same(row["scores"], 3)
    same(row["winners"], 3)
    ev.check(
        len(row["cases"]) == CASES
        and [v["case"] for v in row["cases"]] == list(range(CASES)),
        "Missing synthetic scores",
    )
    for v in row["cases"]:
        ev.sha(v["data"])
        same(v["indices"], 4)
    result = {"score_elements": SAMPLES * m, "indices": (CASES + SAMPLES) * 128}
    for name, replays in [("independent", 1), ("repeated", 12)]:
        vals = measurements(row[name], replays)
        result[name] = {
            "median_us": vals,
            "speedup": {
                "score": vals["score"] / vals["tile"],
                "indices": vals["torch"] / vals["select"],
                "combined": vals["base"] / vals["both"],
            },
        }
    return result


def launches(arm):
    ev.check(arm in ORDER, "Unknown ablation")
    ops = ["input_tile", "rank_tile"] if arm == "both" else ["input256", "rank256_1"]
    if arm != "base":
        ops += ["cut_high", "pick_high", "cut_low", "pick_low", "cut_masks", "cut_emit"]
    # 16 prefix lengths and one continuation in adaptive MTP7.
    return ops * 17


def model(d, profile, ctrl, previous):
    proof = d["proof"]
    ev.check(
        proof == previous["proof"]
        and d["schedule"] == previous["schedule"]
        and proof.keys() == common.CASES.keys(),
        "Missing fixed inputs or changed proposal trace",
    )
    cache = 0
    for tag, n in common.CASES.items():
        cache += common.proof(proof[tag], n)
        if tag in ctrl["traces"]:
            ev.check(
                proof[tag] == common.mask(ctrl["traces"][tag]),
                "Unexpected target logits",
            )
    records = {key: [] for key in ORDER}
    for row, arm in zip(d["runs"], ORDER, strict=True):
        ev.check(
            row["arm"] == arm
            and row["calls"] == launches(arm)
            and row["settings"] == common.source.settings(profile, "rust")
            and row["layout"] == common.source.layout(None)
            and row["schedule"] == d["schedule"]
            and row["proof"] == ev.fingerprint(proof)
            and type(row["peak"]) is int
            and row["peak"] >= common.source.greedy_check.RESIDENT,
            "Different calls, timings or proofs",
        )
        for x, case in zip(row["timed"], [*proof, *reversed(proof)], strict=True):
            ev.check(x["case"] == case, "Wrong prompt order")
            common.clock(x, proof[case])
        records[arm].append(row["timed"])
    pooled = {k: common.rates(a + b) for k, (a, b) in records.items()}
    by_order = {k: [common.rates(a), common.rates(b)] for k, (a, b) in records.items()}
    return {
        "rates": pooled,
        "ordered": by_order,
        "gain_pct": {k: common.compare(pooled["base"], v) for k, v in pooled.items()},
        "order_pct": {
            k: [
                common.compare(a, b)
                for a, b in zip(by_order["base"], vals, strict=True)
            ]
            for k, vals in by_order.items()
        },
        "cache": cache,
        "logits": len(proof) * 128 * ev.V,
        "ids": len(proof) * 128,
        "peak": {
            k: max(v["peak"] for v in d["runs"] if v["arm"] == k) for k in records
        },
    }


def audit(d, a):
    profile = d["profile"]
    refs = common.source.references(a, profile if profile in PROFILES else "channel4")
    retrieval_check.provenance(d, refs[0], SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        len({m["kernel"]["commit"] for m in d["build"].values()}) == 1
        and d["input_seed"] == SEED,
        "Wrong build or input seed",
    )
    if profile == "components":
        return {
            str(row["rows"]): component(row, prefix)
            for row, prefix in zip(d["measurements"], PREFIXES, strict=True)
        }
    ev.check(
        profile in PROFILES
        and d["control"] == ev.fingerprint(refs[1])
        and d["cache"] == refs[3],
        "Changed model or checkpoint",
    )
    old = ev.read(a.panel.parent / "short-mixer" / (profile + ".json"))
    ev.check(
        old["verified"]
        == ev.fingerprint({k: v for k, v in old.items() if k != "verified"})
        and old["verified"] == d["prior"],
        "Changed comparison",
    )
    return model(d, profile, refs[1], old)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = {}
    versions = set()
    for name in ("components", *PROFILES):
        d = ev.read(a.folder / (name + ".json"))
        ev.check(d["profile"] == name, "Wrong result file")
        versions.add(ev.fingerprint(d["build"]))
        result = audit(d, a)
        print(name, result.get("gain_pct", list(result)))
        summary[name] = result
    ev.check(len(versions) == 1, "Mixed builds")
    raw = json.dumps(summary, indent=2, allow_nan=False, sort_keys=True) + "\n"
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(raw)
    ev.check(raw == dst.read_text(), "Stale single-row summary")


if __name__ == "__main__":
    main()
