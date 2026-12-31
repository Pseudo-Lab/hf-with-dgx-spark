"""Compare Channel4 with two independent implementations on the same 450 prompts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import answer_time as clock
import paired
import spark_receipts as s

INPUTS = s.DEST.parent
LAST = "553efb6311599680b8360e5da9fa9331cb9fd1b4"
CURRENT = "2035c6adccb4491143ae83d8b311970d23d8d6ca"
INDEX = "b7dcd55f0232ddeb0a7a73d1f14f5b1faffc9e42268e26fa2afffc595554bd72"
SELECTION = "e27749df2bafe6bced24bf24da7b06bc602b44be562c620c7e82f98a2ce34c2e"
OUTPUT = INPUTS / "competition.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def receipt(path):
    content = path.read_bytes()
    rows = json.loads(content)["runs"]
    sample = [r for r in rows if r["model_family"] == s.MODEL]
    require(
        len(sample) == 82
        and len({r["id"] for r in sample}) == 82
        and sum(r["hardware_group"] == "1× DGX Spark" for r in sample) == 74
        and s.digest(s.pack(sample)) == SELECTION,
        "Qwen4 selection changed",
    )
    return s.digest(content), len(rows)


def sources(old, new):
    import spark_vllm as earlier

    require(
        earlier.SHA == LAST
        and receipt(old) == (earlier.INDEX, 208)
        and receipt(new) == (INDEX, 210),
        "Unexpected leaderboard archives",
    )


def load(path):
    return json.loads((INPUTS / path).read_bytes())


def labels(group):
    ids = [(x["task"], x["subject"], x["row"], x["ids_sha256"]) for x in group]
    require(
        len(set(ids)) == len(ids) == 450
        and all(type(x["correct"]) is bool for x in group),
        "Wrong target",
    )
    return ids


def same(a, b):
    return (a["length"], a["eos"], a["output_sha256"]) == (
        b["length"],
        b["eos"],
        b["output_sha256"],
    )


def target():
    source = load("channel4/channel4/answers.json")
    chart = source["results"]
    runs = [load(f"expert-serial/{j}.json") for j in (0, 5)]
    for r in runs:
        require(
            r["profile"] == "channel4" and r["answers"] == source["verified"],
            "Wrong timing source",
        )
        for t, h, a in zip(r["run"]["timed"], r["proof"], chart, strict=True):
            require(
                t["ids_sha256"] == h["ids_sha256"] == a["ids_sha256"]
                and t["output_sha256"] == h["output_sha256"] == a["output_sha256"]
                and h["logits_sha256"] == a["logits_sha256"]
                and t["output_tokens"] == a["length"]
                and t["eos"] == a["eos"]
                and t["total_ns"] > 0,
                "Changed Channel4 trace",
            )
    times = [
        (a["total_ns"] + b["total_ns"]) / 2e6
        for a, b in zip(*(r["run"]["timed"] for r in runs), strict=True)
    ]
    return chart, times


def paired_comparison(source, times, peer, indices):
    require(labels(source) == labels(peer), "Misaligned peer")
    theirs = [r["total_ms"] for r in peer]
    require(len(times) == 450 and all(v > 0 for v in times + theirs), "Bad times")
    order, ours = clock.cluster(source, times)
    check, other = clock.cluster(peer, theirs)
    require(
        order == check
        and Counter(k for k, _ in order) == {"": 100, **clock.holdout.COUNTS},
        "Population",
    )
    x = paired.aggregates(ours, indices)
    y = paired.aggregates(other, indices)
    gap = [(b[0] - a[0]) * 100 / 450 for a, b in zip(x, y, strict=True)]
    efficiency = [b[0] * a[1] / (a[0] * b[1]) for a, b in zip(x, y, strict=True)]
    both = list(zip(source, peer, strict=True))
    local = sum(r["correct"] for r in source)
    external = sum(r["correct"] for r in peer)
    return {
        "peer_only": sum(b["correct"] and not a["correct"] for a, b in both),
        "ours_only": sum(a["correct"] and not b["correct"] for a, b in both),
        "same_ids": sum(same(a, b) for a, b in both),
        "peer_faster": sum(b < a for a, b in zip(times, theirs, strict=True)),
        "peer_s": sum(theirs) / 1000,
        "correct": external,
        "delta_pp": (external - local) * 100 / 450,
        "delta_interval": paired.interval(gap),
        "correct_min_ratio": external * sum(times) / (local * sum(theirs)),
        "ratio_interval": paired.interval(efficiency),
    }


def compute():
    ref = load("holdout/reference.json")["results"]
    ours, times = target()
    require(labels(ours) == labels(ref), "Changed original")
    counts = {"": 100, **clock.holdout.COUNTS}
    indices = list(
        paired.draws([counts[k] for k in sorted(counts)], paired.REPEATS, paired.SEED)
    )
    peers = {
        "sparkles-df": load("sparkles/df.json")["answers"]["results"],
        "hibana-fast-12": load("external/hibana-fast-12.json")["results"],
    }
    with (INPUTS / "bloomery/paths.csv").open() as f:
        rows = {r["path"]: r for r in csv.DictReader(f) if r["task"] == "all"}
    data = {}
    for k, items in peers.items():
        stats = paired_comparison(ours, times, items, indices)
        require(
            stats["correct"] == int(rows[k]["correct"])
            and abs(stats["peer_s"] - float(rows[k]["wall_seconds"])) < 1e-6
            and sum(same(a, b) for a, b in zip(items, ref, strict=True))
            == int(rows[k]["matching_sequences"]),
            "Wrong peer totals",
        )
        data[k] = stats
    panel = load("spark-82/summary.json")
    require(panel["active"] == 18, "Different cohort")
    return {
        "correct": sum(t["correct"] for t in ours),
        "seconds": sum(times) / 1000,
        "same_bf16": sum(same(a, b) for a, b in zip(ours, ref, strict=True)),
        "seed": paired.SEED,
        "replicates": paired.REPEATS,
        "clusters": sum(counts.values()),
        "peers": data,
        "selection": SELECTION,
        "leaderboard": CURRENT,
        "leaders": {
            k: [v["best"], v["best_rate"]] for k, v in panel["concurrency"].items()
        },
        "c8_local": {
            k: r["complete"]["8"]["median"]
            for k, r in load("spark-cohort/summary.json").items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indices", nargs=2, type=Path, metavar=("PREV", "CURR"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.indices:
        sources(*a.indices)
    raw = s.pack(compute())
    if a.write:
        a.output.write_bytes(raw)
    require(a.output.read_bytes() == raw, "Changed comparisons")
    print("Checked two paired contrasts on 450 GB10 prompts.")


if __name__ == "__main__":
    main()
