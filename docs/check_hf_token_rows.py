"""Time full cold requests and locate expert costs at fixed token row widths."""

import argparse
import json
import math
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_cold as cold
from check_hf_cold import check, ev, panels, pf

OUT = cold.OUT.with_name("hf-token-rows")
DRIVERS = (*cold.DRIVERS, Path(__file__).resolve())
SOURCES = cold.SOURCES | {"src/row_batch.rs"}
WIDTHS = (64, 96, 128)
SEGMENTS = ("whole", "up", "down")


def widths(i):
    check(type(i) is int and i in panels.INDICES, "Wrong worker")
    return WIDTHS if cold.sequence(i)[0] == next(iter(cold.INPUTS)) else WIDTHS[::-1]


def jobs(events, n, arm, *, direct=False, width):
    check(
        not direct
        and arm in ("staged", "w3")
        and n in cold.DEPTHS
        and type(width) is int
        and width in WIDTHS,
        "Wrong long projection",
    )
    normalized = events.copy()
    names = {k: v for k, v in events.items() if k.startswith(("exp_rows", "w3_rows"))}
    if width == 64:
        check(not names, "Nonstandard baseline")
    else:
        kind = "exp" if arm == "staged" else "w3"
        expected = {
            f"{kind}_rows{width}_{side}": f"{kind}_fused_long_{side}"
            for side in ("up", "down")
        }
        check(set(expected) == set(names), "Wrong projection widths")
        for actual, name in expected.items():
            check(
                name not in events
                and type(events[actual]) is int
                and events[actual] == 40,
                "Missing wide jobs",
            )
            normalized[name] = normalized.pop(actual)
    pf.dispatch(normalized, n, arm)
    return normalized


@contextmanager
def profile(api, arm):
    """Events only around the untimed equivalence run. Do not hook model modules."""
    from contextlib import ExitStack
    from importlib import import_module
    from unittest.mock import patch

    import torch

    stage = import_module(api.__name__ + ".exponent_stage")
    pairs = {
        k: [
            tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(40)
        ]
        for k in SEGMENTS
    }
    for row in pairs.values():
        for a, b in row:
            a.record()
            b.record()
    torch.cuda.synchronize()
    hits = dict.fromkeys(SEGMENTS, 0)
    collecting = False
    samples = {}

    def wrapper(fn, part):
        def run(*args, **kwargs):
            nonlocal collecting
            if part != "whole" and not collecting:
                return fn(*args, **kwargs)
            if part == "whole":
                check(not collecting, "Nested expert path")
                collecting = True
            label = args[2].suffix if part == "bf16" else part
            j = hits[label]
            check(j < 40, "Repeated expert work")
            hits[label] += 1
            a, b = pairs[label][j]
            a.record()
            out = fn(*args, **kwargs)
            b.record()
            if part == "whole":
                collecting = False
            return out

        return run

    with ExitStack() as ctx:
        ctx.enter_context(
            patch.object(api.front, "routed", wrapper(api.front.routed, "whole"))
        )
        if arm == "staged":
            ctx.enter_context(
                patch.object(stage, "_project", wrapper(stage._project, "bf16"))
            )
        else:
            ctx.enter_context(
                patch.object(api.front, "_gate_up", wrapper(api.front._gate_up, "up"))
            )
            ctx.enter_context(
                patch.object(
                    api.kernels, "grouped", wrapper(api.kernels.grouped, "down")
                )
            )
        yield samples
    torch.cuda.synchronize()
    check(hits == dict.fromkeys(SEGMENTS, 40), "Incomplete expert timing")
    samples.update(
        {k: [a.elapsed_time(b) for a, b in parts] for k, parts in pairs.items()}
    )


def exercise(runner, tok, buf, d, raw, ref, targets, *, unit):
    import torch

    api = pf.setup(runner, buf, d)
    work = cold.prompts(tok, unit)
    i = d["index"]
    order = cold.sequence(i)
    d["tokenizer"] = cold.VOCAB
    d["policy"] = []
    inputs = {
        k: torch.tensor([work[k]], device=runner.device, dtype=torch.int64)
        for k in work
    }
    for width in widths(i):
        probes = []
        tmp = {"prompt": {}, "events": {}, "arm": d["arm"]}
        costs = {}
        print(i, width, "begin", file=sys.stderr, flush=True)
        with (
            panels.session(runner, "both", probes) as seen,
            api.front._projection_rows(width, width) if width != 64 else nullcontext(),
        ):
            for k in order:
                with profile(api, d["arm"]) as cost:
                    row, _ = pf.first(
                        runner,
                        api,
                        inputs[k],
                        cold.depth(k),
                        k,
                        tmp,
                        verify_launches=partial(jobs, width=width),
                    )
                row["text"] = cold.public.digest(
                    cold.text_bytes(tok, [row["id"]]).encode()
                )
                costs[k] = cost
            proof = ev.fingerprint(tmp["prompt"])
            if not d["policy"]:
                d["prompt"] = tmp["prompt"]
            check(d["prompt"] == tmp["prompt"], "Changed route, score or cache")
            print(i, width, "proof", proof, file=sys.stderr, flush=True)
            ticks = []
            for k in order:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                output, _ = runner.generate(inputs[k], 1)
                torch.cuda.synchronize()
                ticks.append([k, *output, perf_counter_ns() - start])
            print(i, width, "single", ticks, file=sys.stderr, flush=True)
            http = cold.run_http(runner, tok, work, order[::-1])
        check(
            dict(seen) == cold.counts("both"), "Wrong attention launches " + str(seen)
        )
        d["policy"].append(
            {
                "width": width,
                "launches": dict(seen),
                "probes": probes,
                "proof": proof,
                "ticks": ticks,
                "http": http,
                "events": tmp["events"],
                "expert_ms": costs,
            }
        )
        if width == 64:
            d["events"] = tmp["events"]
        print(
            i,
            width,
            "clients",
            [round(c["chunks"][0] / 1e6, 2) for c in http["clients"]],
            file=sys.stderr,
            flush=True,
        )


def expert_samples(cost):
    check(set(cost) == set(SEGMENTS), "Wrong event labels")
    for xs in cost.values():
        check(
            len(xs) == 40
            and all(
                type(x) is float and math.isfinite(x) and 0 < x < 900000 for x in xs
            ),
            "Bad layer time",
        )
    for whole, a, b in zip(*(cost[k] for k in SEGMENTS), strict=True):
        check(whole + 0.002 >= a + b, "Events not nested")
    return {k: round(sum(v) * 1e6) for k, v in cost.items()}


def trace(d, i, parent):
    order = cold.sequence(i)
    p = d["prompt"]
    check(
        d["arm"] == parent["arm"]
        and d["tokenizer"] == cold.VOCAB
        and d["events"] == parent["events"]
        and p == parent["prompt"],
        "Changed 64-row baseline or route",
    )
    proof = ev.fingerprint(p)
    clocks = {}
    for row, w in zip(d["policy"], widths(i), strict=True):
        check(
            type(row["width"]) is int
            and row["width"] == w
            and row["proof"] == proof
            and row["launches"] == cold.counts("both"),
            "Wrong policy",
        )
        check(
            [x["tokens"] for x in row["probes"]]
            == list(dict.fromkeys(map(cold.depth, order)))
            and all(cold.positive(x["ns"]) for x in row["probes"]),
            "Missing first-use probes",
        )
        check(
            set(row["events"]) == set(row["expert_ms"]) == set(order),
            "Wrong expert prompts",
        )
        times = {k: {} for k in (*SEGMENTS, "device")}
        for (key, token, ns), k in zip(row["ticks"], order, strict=True):
            check(
                key == k
                and type(token) is int
                and token == p[k]["id"]
                and cold.positive(ns),
                "Invalid clock or generated token",
            )
            normal = jobs(row["events"][k], cold.depth(k), d["arm"], width=w)
            check(normal == d["events"][k], "Different expert counts")
            times["device"][k] = ns
            for part, elapsed in expert_samples(row["expert_ms"][k]).items():
                times[part][k] = elapsed
        times["http"] = cold.verify_http(row["http"], order[::-1], p)
        clocks[w] = times
    return {"clocks": clocks, "proof": proof}


def audit(d, inputs, i, git):
    prior = ev.read(inputs / "hf-cold" / pf.filename(i))
    _, anchor = cold.audit(prior, inputs, i, git)
    control = ev.read(inputs / "hf-prefill" / pf.filename(i))
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=cold.OPTIONS,
        sources=SOURCES,
        cli_reference=control["prompt"],
    )
    row = trace(d, i, prior)
    return common, row | {k: anchor[k] for k in ("cache_elements", "vocabulary_values")}


def timing(group, n, boundary):
    keys = [k for k in cold.INPUTS if cold.depth(k) == n]
    clocks = {
        w: [[r["clocks"][w][boundary][k] for k in keys] for r in group] for w in WIDTHS
    }
    flat = {w: [x for trial in runs for x in trial] for w, runs in clocks.items()}
    out = {}
    for w, times in flat.items():
        check(len(times) == 6 and all(x > 0 for x in times), "Incomplete timings")
        ratio = [a / b for a, b in zip(flat[64], times, strict=True)]
        row = {
            "median_ms": median(times) / 1e6,
            "range_ms": [min(times) / 1e6, max(times) / 1e6],
            "process_ms": [median(v) / 1e6 for v in clocks[w]],
            "ratio": sum(flat[64]) / sum(times),
            "paired": ratio,
            "wins": sum(x > 1 for x in ratio),
        }
        if boundary in ("device", "http"):
            row["median_tps"] = median([n * 1e9 / x for x in times])
        out[str(w)] = row
    return out


def compare(records):
    out = {}
    for name, indices in (("bf16", (3, 4)), ("w3", (0, 7))):
        group = [records[i] for i in indices]
        a, b = group
        check(a["proof"] == b["proof"], "Different model evidence")
        out[name] = {k: a[k] for k in ("proof", "vocabulary_values", "cache_elements")}
        out[name]["first"] = {
            str(n): {p: timing(group, n, p) for p in ("device", "http", *SEGMENTS)}
            for n in cold.DEPTHS
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=panels.INDICES)
    for k in ("root", "cached", "fixtures", "repo"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.repo:
        unit = cold.from_repo(a.repo)
    if a.measure is not None:
        check(
            a.repo and a.root and a.fixtures and not a.write and a.git,
            "Missing source or fresh-process arguments",
        )
        check(
            cold.public.digest(
                (a.root / "tokenizer-compat" / "tokenizer.json").read_bytes()
            )
            == cold.VOCAB,
            "Different tokenizer",
        )
        pf.measure(
            a,
            probe=partial(exercise, unit=unit),
            validate=audit,
            drivers=DRIVERS,
            options=cold.OPTIONS,
            sources=SOURCES,
        )
        return
    records = {}
    common = None
    for i in panels.INDICES:
        cur, records[i] = audit(ev.read(a.folder / pf.filename(i)), a.inputs, i, a.git)
        check(common is None or cur == common, "Different builds")
        common = cur
    summary = compare(records)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
            f.write("\n")
    check(summary == ev.read(path), "Stale expert timing summary")
    print(summary)


if __name__ == "__main__":
    main()
