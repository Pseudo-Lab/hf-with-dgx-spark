"""Compare three GB10 DeltaNet preparation schedules on identical Qwen 4 requests."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_prefill as pf
from check_hf_prefill import ev

OUT = pf.OUT.parent / "hf-panels"
DRIVERS = (*pf.DRIVERS, Path(__file__).resolve())
# These indices select W3, staged BF16, staged BF16 and W3 respectively.
INDICES = (0, 3, 4, 7)
NAMES = {
    "external": "fused_delta_prepare",
    "inline": "fused_delta_inline",
    "panels": "fused_delta_panels",
}


def policies(i):
    ev.check(type(i) is int and i in INDICES, "Unknown panel worker")
    order = tuple(NAMES)
    return order if i in INDICES[:2] else order[::-1]


def launches(i, policy):
    # One first-token proof and two clocks per prompt, a proof and clock
    # for each entire answer, plus an independent 32-token W3 check.
    n = 3 * sum(n >= 256 for n in pf.LENGTHS.values()) + 2 * sum(
        pf.LENGTHS[k] >= 256 for k in pf.ANSWERS
    )
    n += int(pf.config(i)[1] == "w3")
    return {NAMES[policy]: n * 30}


def proof(d):
    return ev.fingerprint([d["prompt"], d["events"], d["answer"], d.get("w3_answer")])


def sweep(runner, tok, buf, d, raw, ref, targets):
    from copy import deepcopy
    from time import perf_counter_ns

    import torch

    i = d["index"]
    results = []
    for policy in policies(i):
        local = deepcopy(d)
        # Keep the full model, allocator, decoder and graph policy fixed.
        # No reference call or extra comparison takes place inside a timer.
        torch.cuda.synchronize()
        start = perf_counter_ns()
        with runner.attention.fused_delta_prepare(
            inline_decay=policy == "inline", panels=policy == "panels"
        ) as seen:
            pf.run(runner, tok, buf, local, raw, ref, targets)
        torch.cuda.synchronize()
        ev.check(
            seen == launches(i, policy),
            "Fallback or unexpected panel calls " + str(seen),
        )
        stamp = proof(local)
        if results:
            ev.check(stamp == proof(results[0][1]), "Different Qwen 4 trace")
        results.append((policy, local, dict(seen)))
        print(
            i,
            policy,
            "complete",
            stamp,
            dict(seen),
            round((perf_counter_ns() - start) / 1e9, 3),
            file=sys.stderr,
            flush=True,
        )

    # The full fingerprints are identical. Store each proof once, and keep
    # separate per-path digests, counters, timings and timed generation IDs.
    external = next(sample for label, sample, _ in results if label == "external")
    d.update(external)
    d["decay"] = []
    for label, sample, counter in results:
        row = {"policy": label, "launches": counter, "proof": proof(sample)}
        if label != "external":
            row.update(calls=sample["calls"], complete=sample["complete"])
        d["decay"].append(row)


def variants(d):
    i = d["index"]
    ev.check(
        [v["policy"] for v in d["decay"]] == list(policies(i)), "Wrong phase order"
    )
    stamp = proof(d)
    out = {}
    for entry in d["decay"]:
        label = entry["policy"]
        required = {"policy", "proof", "launches"}
        if label != "external":
            required |= {"calls", "complete"}
        ev.check(
            entry.keys() == required and entry["proof"] == stamp,
            "Changed phase proof or fields",
        )
        ev.check(
            entry["launches"] == launches(i, label)
            and all(type(v) is int for v in entry["launches"].values()),
            "Bad dispatch count",
        )
        sample = (
            d
            if label == "external"
            else dict(d, calls=entry["calls"], complete=entry["complete"])
        )
        pf.timing(sample, i)
        out[label] = sample
    return out


def audit(d, inputs, i, git):
    common = pf.audit(d, inputs, i, git, drivers=DRIVERS)
    variants(d)
    # Also compare both precisions to separate processes that used the
    # previous, unmodified external-decay implementation.
    prior = ev.read(inputs / "hf-prefill" / pf.filename(i))
    pf.audit(prior, inputs, i, git)
    ev.check(proof(d) == proof(prior), "Different trace from earlier build")
    return common


def aggregate(rows):
    ev.check(
        [d["index"] for d in rows] == list(INDICES), "Missing worker or invalid order"
    )
    splits = {d["index"]: variants(d) for d in rows}
    out = {}
    for mode in ("bf16", "w3-shared"):
        group = [d for d in rows if d["mode"] == mode]
        ev.check(
            len(group) == 2 and proof(group[0]) == proof(group[1]), "Different workers"
        )
        summary = out[mode] = {"proof": proof(group[0]), "cases": {}, "suite": {}}
        for label in NAMES:
            workers = [splits[d["index"]][label] for d in group]
            for k, n in pf.LENGTHS.items():
                pair = [[t["ns"] for t in s["calls"] if t["key"] == k] for s in workers]
                ev.check(all(len(v) == 2 for v in pair), "Missing first-token clock")
                samples = [t for times in pair for t in times]
                mid = median(samples)
                summary["cases"].setdefault(k, {})[label] = {
                    "median_ms": mid / 1e6,
                    "input_tps": n * 1e9 / mid,
                    "workers_ms": [median(x) / 1e6 for x in pair],
                    "min_ms": min(samples) / 1e6,
                    "max_ms": max(samples) / 1e6,
                }
            tokens = sum(p["tokens"] for p in workers[0]["answer"].values())
            complete = [sum(t["total_ns"] for t in s["complete"]) for s in workers]
            # Omit only the short 38-token negative control.
            total = [
                sum(t["ns"] for t in s["calls"] if pf.LENGTHS[t["key"]] >= 256) / 2
                for s in workers
            ]
            count = sum(n for n in pf.LENGTHS.values() if n >= 256)
            summary["suite"][label] = {
                "first_ms": [t / 1e6 for t in total],
                "input_tokens": count,
                "input_tps": count * 1e9 / median(total),
                "answer_tokens": tokens,
                "complete_s": [t / 1e9 for t in complete],
                "end_to_end_tps": tokens * 1e9 / median(complete),
            }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", choices=INDICES, type=int)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--root", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.measure is not None:
        ev.check(
            a.folder.resolve() != (a.inputs / "hf-prefill").resolve(),
            "Input and output folders overlap",
        )
        return pf.measure(a, probe=sweep, validate=audit, drivers=DRIVERS)
    rows = []
    common = None
    for i in INDICES:
        d = ev.read(a.folder / pf.filename(i))
        tag = audit(d, a.inputs, i, a.git)
        if common is None:
            common = tag
        ev.check(common == tag, "Mixed kernel packages")
        rows.append(d)
    result = aggregate(rows)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different panel summary")
    for key in result:
        print(key, result[key]["suite"])


if __name__ == "__main__":
    main()
