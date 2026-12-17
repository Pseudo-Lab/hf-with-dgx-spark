"""Audit a single-device, 32-slot replay of the published GB10 FP8 MTP workload."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import evidence as ev
import gpuwerk_loads as peer
import packed_queue_check as queue
import public_suite
import retrieval_check
import search_check

PROFILE = queue.micro.PEER
LABEL = "vllm-qwen4-fp8-mtp3"
LIMIT = 512
WIDTH = 32
INPUT_STAMP = "dc934df222ba30e72cdba5ceafb015ff4c318c848f3ccebd369f7e248b821278"
OUT = ev.OUT.parent / "gpuwerk-32"
SOURCES = queue.sources(PROFILE, shared=True) | {
    "gpuwerk32_run.py",
    "gpuwerk32_check.py",
    "gpuwerk_loads.py",
    "public_suite.py",
    "dash_run.py",
    "record.py",
    "accuracy.py",
}


def requests(path):
    prompts = public_suite.prompts(path)
    base = (prompts + prompts[:4]) * 4
    for run in (1, 2):
        for i, (kind, text) in enumerate(base):
            tag = f"c32r{run}n{i}"
            yield run, i, kind, f"[request {LABEL}-{tag}]\n{text}"


def launches():
    result = []
    pair = ["mixer_i8_down32", "mixer_i8_up32"]
    for layer in range(40):
        p = "" if layer % 4 == 3 else "z_"
        result.extend(
            pair
            + [f"{p}panel_i8_2048_32", f"{p}panel_i8_4096_32"]
            + pair
            + ["w3_tiles_up", "w3_tiles_down"]
        )
    return result + pair


def inputs(meta):
    ev.check(
        len(meta) == 128 and ev.fingerprint(meta) == INPUT_STAMP,
        "Changed tokenized input or trial order",
    )
    ev.check(len({row["ids"] for row in meta}) == 128, "Repeated input IDs")
    for i, row in enumerate(meta):
        ev.check(
            row["run"] == 1 + i // 64
            and row["index"] == i % 64
            and type(row["length"]) is int
            and 13 <= row["length"] <= 2049 - LIMIT,
            "Unexpected prompt",
        )
        ev.sha(row["ids"])


def audit_proof(meta, proof):
    n = proof["tokens"]
    ev.check(
        type(n) is int
        and 1 <= n <= LIMIT
        and type(proof["eos"]) is bool
        and (n == LIMIT or proof["eos"]),
        "Missing greedy termination",
    )
    ev.sha(proof["output"])
    ev.sha(proof["logits"])
    ev.cache_size(proof["cache"], meta["length"] + n - 1)


def timeline(events, gold, elapsed):
    ev.check(
        type(elapsed) is int and elapsed > 0 and len(events) == len(gold) == 2 * WIDTH,
        "Wrong trial size",
    )
    last = [-1] * WIDTH
    steps = [0] * WIDTH
    order = []
    start = 0
    for j, (event, oracle) in enumerate(zip(events, gold, strict=True)):
        slot = event["slot"]
        n = event["tokens"]
        ev.check(
            type(slot) is int
            and 0 <= slot < WIDTH
            and type(n) is int
            and n == oracle["tokens"]
            and event["output"] == oracle["output"],
            "Wrong output",
        )
        begin, first, end, a, b = [
            event[k]
            for k in ("start_ns", "first_ns", "last_ns", "first_step", "last_step")
        ]
        ev.check(
            all(type(v) is int for v in (begin, first, end, a, b))
            and start < begin <= first <= end <= elapsed
            and (n == 1) == (end == first)
            and begin > last[slot]
            and b - a == n - 1
            and a == steps[slot],
            "Reused a live slot or invalid event time",
        )
        if j < WIDTH:
            ev.check(slot == j and a == 0, "Initial FIFO wave")
        last[slot] = end
        steps[slot] = b
        start = begin
        order.append((slot, a, b))
    return order


def audit_run(d, meta):
    ev.check(
        len(meta) == len(d["serial"]) == 2 * WIDTH and d["verified"] == d["serial"],
        "Missing proofs or changed bits",
    )
    for row, proof in zip(meta, d["serial"], strict=True):
        audit_proof(row, proof)
    timed = d["events"]
    admission = timeline(timed, d["serial"], d["ns"])
    ev.check(
        d["schedule"] == [list(t) for t in admission]
        and d["steps"] == max(x[-1] for x in admission),
        "Different replay or slot schedule",
    )
    ev.check(
        d["plans"] == d["heads"] * 40
        and d["heads"] >= WIDTH // queue.GROUP
        and type(d["heads"]) is int,
        "Unexpected joint prefill",
    )
    count = sum(x["tokens"] for x in timed)
    # A queued request starts waiting as soon as a previous answer ends.
    # This includes any delay inside a wave before a slot starts its own prefill.
    starts = [0] * WIDTH + sorted(x["last_ns"] for x in timed)[:WIDTH]
    waits = [
        (item["first_ns"] - s) / 1e6 for item, s in zip(timed, starts, strict=True)
    ]
    ev.check(min(waits) > 0, "Invalid readiness time")
    return {
        "tokens": count,
        "elapsed_s": d["ns"] / 1e9,
        "tps": count * 1e9 / d["ns"],
        "median_ready_ms": median(waits),
        "mean_decode": mean(
            (x["tokens"] - 1) * 1e9 / (x["last_ns"] - x["first_ns"])
            for x in timed
            if x["tokens"] > 1
        ),
        "eos": sum(r["eos"] for r in d["serial"]),
    }


def audit(d, refs, git):
    ref, ctrl, _labels, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    inputs(d["inputs"])
    ev.check(
        len({x["kernel"]["commit"] for x in d["build"].values()}) == 1
        and d["cache"] == sha
        and d["profile"] == PROFILE == "ring-mid"
        and d["traces"] == ev.fingerprint(ctrl["traces"])
        and d["control"] == ctrl["verified"]
        and d["capacity"] == 2048
        and d["width"] == WIDTH
        and d["group"] == queue.GROUP
        and d["tile"] == queue.PANELS
        and d["prefill_bytes"] == queue.micro.greedy_check.RESIDENT
        and d["delta_bytes"] == 7864320
        and d["gate_kv_bytes"] > 0
        and d["calls"] == launches()
        and d["label"] == LABEL
        and d["bench"] == public_suite.BENCH_SHA,
        "Changed implementation, target or input",
    )
    ev.check(
        len(d["runs"]) == 2
        and all(
            type(d[k]) is int and d[k] > 0 for k in ("setup_ns", "peak", "timing_peak")
        )
        and d["peak"] >= d["timing_peak"] >= d["prefill_bytes"],
        "Wrong trial or footprint",
    )
    stats = [
        audit_run(x, d["inputs"][i * 64 : (i + 1) * 64])
        for i, x in enumerate(d["runs"])
    ]
    count = sum(x["tokens"] for x in stats)
    time = sum(r["ns"] for r in d["runs"]) / 1e9
    reference = peer.inspect(peer.OUT)[LABEL]["32"]
    return {
        "trials": stats,
        "tokens": count,
        "seconds": time,
        "pooled": count / time,
        "mean_rate": mean(x["tps"] for x in stats),
        "same_length_ratio": (
            count / time / reference["pooled_rate"]
            if count == reference["tokens"]
            else None
        ),
    }


def options(p):
    queue.args(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    a = p.parse_args()
    d = ev.read(a.folder / "w3.json")
    summary = audit(d, queue.references(a, PROFILE), a.git)
    file = a.folder / "summary.json"
    payload = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(payload)
    ev.check(file.read_text() == payload, "Stale 32-slot report")
    print("Verified 128 prompts", summary)
