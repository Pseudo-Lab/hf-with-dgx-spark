"""Compare GB10 prefill schedules on identical Qwen 4 prompts and answers."""

import argparse
import json
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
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


PROJECTIONS = ("separate", "joint")


QSA = ("sparse", "grouped", "combined")
CHANNELS = ("combined", "channels")
TILES = ("base", "tiles", "head_order", "both")
PAIR_START = 30720


def phases(heads=False, grouped=False, channels=False, tiles=False):
    ev.check(sum((heads, grouped, channels, tiles)) <= 1, "Choose one panel comparison")
    if tiles:
        return TILES
    if channels:
        return CHANNELS
    if grouped:
        return QSA
    return PROJECTIONS if heads else tuple(NAMES)


def policies(i, heads=False, grouped=False, channels=False, tiles=False):
    ev.check(type(i) is int and i in INDICES, "Unknown panel worker")
    order = phases(heads, grouped, channels, tiles)
    return order if i in INDICES[:2] else order[::-1]


def launches(i, policy):
    # One first-token proof and two clocks per prompt, a proof and clock
    # for each entire answer, plus an independent 32-token W3 check.
    lengths = list(pf.LENGTHS.values()) * 3 + [pf.LENGTHS[k] for k in pf.ANSWERS] * 2
    if pf.config(i)[1] == "w3":
        lengths.append(pf.LENGTHS["pp1"])
    if policy in QSA or policy in CHANNELS or policy in TILES:
        combined = policy in CHANNELS or policy in TILES
        name = (
            "attend_sparse"
            if policy == "sparse"
            else ("attend_channels" if policy == "channels" else "attend_grouped")
        )
        if policy in TILES:
            order = (
                "delta_scan_heads" if policy in ("both", "head_order") else "delta_scan"
            )
            stats = launches(i, "joint") | launches(i, "panels")
            stats[order] = 30 * sum(n >= 256 for n in lengths)
            if policy in ("both", "tiles"):
                stats.update(
                    attend_pairs=10 * sum(n >= PAIR_START for n in lengths),
                    attend_bands=10 * sum(2048 < n < PAIR_START for n in lengths),
                )
            else:
                stats["attend_grouped"] = 10 * sum(n > 2048 for n in lengths)
            return stats
        return (
            launches(i, "joint" if combined else "separate")
            | launches(i, "panels" if combined else "external")
            | {name: 10 * sum(n > 2048 for n in lengths)}
        )
    if policy not in PROJECTIONS:
        return {NAMES[policy]: 30 * sum(n >= 256 for n in lengths)}
    calls = {
        "prompt_mix32": 81 * sum(n > 2048 for n in lengths),
        "prompt_mix64": 81 * sum(256 <= n <= 2048 for n in lengths),
    }
    if policy == "joint":
        lengths = [n for n in lengths if n > 6144]
        calls.update(prompt_heads=80 * len(lengths), heads_probes=len(set(lengths)))
    return calls


@contextmanager
def session(runner, policy, measurements):
    if policy in QSA or policy in CHANNELS or policy in TILES:
        combined = policy in CHANNELS or policy in TILES
        if policy in TILES:
            from importlib import import_module

            attention = import_module(runner.attention.__name__ + ".prompt")
            ev.check(attention._PAIR_START == PAIR_START, "Different tile threshold")
        # Preserve identical decoder state and model weights even when
        # the CLI-selected combination is first in the reversed worker.
        with (
            session(
                runner, "joint" if combined else "separate", measurements
            ) as projection,
            session(
                runner, "panels" if combined else "external", measurements
            ) as decay,
            runner.attention.pipelined_qsa(
                skip_empty=True,
                grouped=policy != "sparse",
                **({"channel_blocks": True} if policy == "channels" else {}),
                **({"prompt_tiles": "auto"} if policy in ("both", "tiles") else {}),
            ) as qsa,
            (
                runner.attention.rust_scan(head_first=policy in ("both", "head_order"))
                if policy in TILES
                else nullcontext({})
            ) as scan,
        ):
            merged = {}
            yield merged
        merged.update(projection)
        merged.update(decay)
        merged.update(qsa)
        merged.update(scan)
        return
    if policy not in PROJECTIONS:
        with runner.attention.fused_delta_prepare(
            inline_decay=policy == "inline", panels=policy == "panels"
        ) as seen:
            yield seen
        return
    from importlib import import_module
    from time import perf_counter_ns
    from unittest.mock import patch

    import torch

    module = import_module(type(runner).__module__.rsplit(".", 1)[0] + ".prompt_mix")
    owner, _, counts = module._PLAN.get()
    verdicts = module._HEADS.get()
    ev.check(
        owner is runner and verdicts == {}, "Expected the requested, unused heads path"
    )
    # Start both arms with the same decoder. Only switch off the joint
    # dispatch for the control, including when it runs second.
    calls = counts.copy()
    token = module._HEADS.set(verdicts if policy == "joint" else None)
    probe = module.prompt_heads._probe

    def clocked(binding, dev, table, n, *layout):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        ok = probe(binding, dev, table, n, *layout)
        torch.cuda.synchronize()
        measurements.append({"tokens": n, "ns": perf_counter_ns() - start})
        ev.check(ok, "BLAS probe failed")
        return ok

    delta = {}
    try:
        with patch.object(module.prompt_heads, "_probe", clocked):
            yield delta
    finally:
        module._HEADS.reset(token)
    delta.update(counts - calls)
    # The candidate must run on its own empty map irrespective of order.
    verdicts.clear()


def probe_checks(i, probes, *, channels=False, tiles=False):
    lengths = [pf.LENGTHS[k] for k in pf.order(i) if pf.LENGTHS[k] > 6144]
    ev.check(
        [t["tokens"] for t in probes]
        == list(dict.fromkeys(lengths))
        * (len(TILES) if tiles else 2 if channels else 1)
        and all(
            t.keys() == {"tokens", "ns"}
            and type(t["tokens"]) is int
            and type(t["ns"]) is int
            and t["ns"] > 0
            for t in probes
        ),
        "Missing or repeated shape qualification",
    )


def proof(d):
    return ev.fingerprint([d["prompt"], d["events"], d["answer"], d.get("w3_answer")])


def sweep(
    runner,
    tok,
    buf,
    d,
    raw,
    ref,
    targets,
    *,
    heads=False,
    grouped=False,
    channels=False,
    tiles=False,
):
    from copy import deepcopy
    from time import perf_counter_ns

    import torch

    i = d["index"]
    results = []
    probes = []
    for policy in policies(i, heads, grouped, channels, tiles):
        local = deepcopy(d)
        # Keep the full model, allocator, decoder and graph policy fixed.
        # No reference call or extra comparison takes place inside a timer.
        torch.cuda.synchronize()
        start = perf_counter_ns()
        with session(runner, policy, probes) as seen:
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
    key = (
        "tiles"
        if tiles
        else "channels"
        if channels
        else "qsa"
        if grouped
        else ("heads" if heads else "decay")
    )
    base = phases(heads, grouped, channels, tiles)[0]
    if heads or grouped or channels or tiles:
        probe_checks(i, probes, channels=channels, tiles=tiles)
        d["probes"] = probes
    external = next(sample for label, sample, _ in results if label == base)
    d.update(external)
    d[key] = []
    for label, sample, counter in results:
        row = {"policy": label, "launches": counter, "proof": proof(sample)}
        if label != base:
            row.update(calls=sample["calls"], complete=sample["complete"])
        d[key].append(row)


def variants(d, heads=False, grouped=False, channels=False, tiles=False):
    i = d["index"]
    key = (
        "tiles"
        if tiles
        else "channels"
        if channels
        else "qsa"
        if grouped
        else ("heads" if heads else "decay")
    )
    base = phases(heads, grouped, channels, tiles)[0]
    if heads or grouped or channels or tiles:
        probe_checks(i, d["probes"], channels=channels, tiles=tiles)
    ev.check(
        [v["policy"] for v in d[key]]
        == list(policies(i, heads, grouped, channels, tiles)),
        "Wrong phase order",
    )
    stamp = proof(d)
    out = {}
    for entry in d[key]:
        label = entry["policy"]
        required = {"policy", "proof", "launches"}
        if label != base:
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
            if label == base
            else dict(d, calls=entry["calls"], complete=entry["complete"])
        )
        pf.timing(sample, i)
        out[label] = sample
    return out


def options(heads, grouped=False, channels=False, tiles=False):
    phases(heads, grouped, channels, tiles)
    if tiles:
        return (
            "--grouped-query-prefill",
            "--prompt-heads",
            "--delta-panels",
            "--qsa-prompt-tiles",
            "auto",
            "--delta-head-order",
        )
    if channels:
        return (
            "--grouped-query-prefill",
            "--prompt-heads",
            "--delta-panels",
            "--qsa-channel-blocks",
        )
    if grouped:
        return ("--grouped-query-prefill", "--prompt-heads", "--delta-panels")
    return ("--prompt-heads",) if heads else ()


def audit(
    d, inputs, i, git, *, heads=False, grouped=False, channels=False, tiles=False
):
    common = pf.audit(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=options(heads, grouped, channels, tiles),
    )
    variants(d, heads, grouped, channels, tiles)
    # Also compare both precisions to separate processes that used the
    # previous, unmodified external-decay implementation.
    prior = ev.read(inputs / "hf-prefill" / pf.filename(i))
    pf.audit(prior, inputs, i, git)
    ev.check(proof(d) == proof(prior), "Different trace from earlier build")
    return common


def aggregate(rows, heads=False, grouped=False, channels=False, tiles=False):
    ev.check(
        [d["index"] for d in rows] == list(INDICES), "Missing worker or invalid order"
    )
    splits = {d["index"]: variants(d, heads, grouped, channels, tiles) for d in rows}
    out = {}
    for mode in ("bf16", "w3-shared"):
        group = [d for d in rows if d["mode"] == mode]
        ev.check(
            len(group) == 2 and proof(group[0]) == proof(group[1]), "Different workers"
        )
        summary = out[mode] = {"proof": proof(group[0]), "cases": {}, "suite": {}}
        for label in phases(heads, grouped, channels, tiles):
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
    p.add_argument("--folder", type=Path)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument(
        "--tiles",
        action="store_true",
        help="Cross prompt tile choice with DeltaNet block order in one build",
    )
    variant.add_argument(
        "--channels",
        action="store_true",
        help="Compare one or two value passes per warp with grouped QSA, joint heads and DeltaNet panels",
    )
    variant.add_argument(
        "--grouped",
        action="store_true",
        help="Compare sparse QSA, grouped QSA, and grouped QSA plus joint heads and DeltaNet panels",
    )
    variant.add_argument(
        "--heads",
        action="store_true",
        help="Use --prompt-heads and compare to the original separate projection order",
    )
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--root", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (
        OUT.with_name("hf-tiles")
        if a.tiles
        else OUT.with_name("hf-channels")
        if a.channels
        else OUT.with_name("hf-grouped")
        if a.grouped
        else (OUT.with_name("hf-heads") if a.heads else OUT)
    )
    if a.measure is not None:
        ev.check(
            a.folder.resolve() != (a.inputs / "hf-prefill").resolve(),
            "Input and output folders overlap",
        )
        return pf.measure(
            a,
            probe=partial(
                sweep,
                heads=a.heads,
                grouped=a.grouped,
                channels=a.channels,
                tiles=a.tiles,
            ),
            validate=partial(
                audit,
                heads=a.heads,
                grouped=a.grouped,
                channels=a.channels,
                tiles=a.tiles,
            ),
            drivers=DRIVERS,
            options=options(a.heads, a.grouped, a.channels, a.tiles),
        )
    rows = []
    common = None
    for i in INDICES:
        d = ev.read(a.folder / pf.filename(i))
        tag = audit(
            d,
            a.inputs,
            i,
            a.git,
            heads=a.heads,
            grouped=a.grouped,
            channels=a.channels,
            tiles=a.tiles,
        )
        if common is None:
            common = tag
        ev.check(common == tag, "Mixed kernel packages")
        rows.append(d)
    result = aggregate(rows, a.heads, a.grouped, a.channels, a.tiles)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different panel summary")
    for key in result:
        print(key, result[key]["suite"])


if __name__ == "__main__":
    main()
