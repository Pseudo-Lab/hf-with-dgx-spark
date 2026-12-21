"""Compare prompt-head geometry on the same Qwen4 weights, routes and cold requests."""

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

import check_hf_value_http as value_http
from check_hf_value_http import check, cold, ev, panels, pf, rows

OUT = cold.OUT.with_name("hf-head-http")
DRIVERS = (*value_http.DRIVERS, Path(__file__).resolve())
SOURCES = value_http.SOURCES | {"src/prompt_heads.rs"}
POLICIES = ("grouped64", "rows32", "rows64", "panels64")


def policies(i):
    check(type(i) is int and i in panels.INDICES, "Wrong worker")
    return POLICIES if i in (0, 3) else POLICIES[::-1]


def options(i):
    return (
        *value_http.OPTIONS,
        "--prompt-head-tiles",
        "panels64" if i in (0, 3) else "rows64",
    )


def counts(p):
    check(p in POLICIES, "Wrong layout")
    if p == "grouped64":
        return cold.counts("base")
    counter = cold.counts("both")
    for key in ("attend_bands", "attend_pairs"):
        counter[key + "8"] = counter.pop(key)
    if p != "rows32":
        counter["prompt_heads_" + p] = counter.pop("prompt_heads")
    if p == "panels64":
        counter["heads_panel_copies"] = 80
    return counter


@contextmanager
def session(runner, api, p, probes):
    """Recreate the private head verdict dictionary before each layout."""
    from importlib import import_module

    mix = import_module(api.__name__ + ".prompt_mix")
    plan = mix.prompt_heads.HeadPlan(p) if p in ("rows64", "panels64") else {}
    old = mix._HEADS.set(plan)
    base = p == "grouped64"
    merged = {}
    try:
        with (
            panels.session(runner, "base" if base else "both", probes) as seen,
            nullcontext({})
            if base
            else runner.attention.pipelined_qsa(
                skip_empty=True, grouped=True, prompt_tiles="values8"
            ) as qsa,
            nullcontext() if base else api.front._projection_rows(128, 128),
        ):
            yield merged, mix.prompt_heads
        check(not set(qsa).intersection(seen), "Overlapping QSA")
        merged.update(seen | dict(qsa))
        check(merged == counts(p), "Changed dispatch " + str(merged))
        if p == "panels64":
            check(
                len(plan.panels) == 80
                and sum(v[-1].nbytes for v in plan.panels.values()) == 320 * 2**20,
                "Wrong persistent panel size",
            )
    finally:
        mix._HEADS.reset(old)


@contextmanager
def clocked(mod, n, p, first):
    """Keep event timing and shape checks out of the direct and HTTP requests."""
    from unittest.mock import patch

    import torch

    mode = p if p in ("rows64", "panels64") else None
    expected = 80 + int(first)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(expected)
    ]
    for a, b in events:
        a.record()
        b.record()
    torch.cuda.synchronize()
    pos = 0
    samples = []
    op = mod._run

    def wrap(binding, x, w, g, t, *extra):
        nonlocal pos
        check(
            x.size(1) == n and extra == ((mode,) if mode else ()) and pos < expected,
            "Wrong prompt tile",
        )
        a, b = events[pos]
        pos += 1
        a.record()
        out = op(binding, x, w, g, t, *extra)
        b.record()
        return out

    with patch.object(mod, "_run", wrap):
        yield samples
    torch.cuda.synchronize()
    check(pos == expected, "Missing prompt heads")
    # First call for a new length was the synthetic qualification.
    samples.extend(a.elapsed_time(b) for a, b in events[int(first) :])


def exercise(runner, tok, buf, d, raw, ref, targets, *, unit):
    import torch

    api = pf.setup(runner, buf, d)
    (cli,) = [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{")]
    d["selected"] = cli["prompt_head_tiles_requested"]
    work = cold.prompts(tok, unit)
    i = d["index"]
    order = cold.sequence(i)
    d.update(tokenizer=cold.VOCAB, policy=[])
    inputs = {
        k: torch.tensor([work[k]], device=runner.device, dtype=torch.int64)
        for k in work
    }
    for p in policies(i):
        probes = []
        tmp = {"prompt": {}, "events": {}, "arm": d["arm"]}
        width = 64 if p == "grouped64" else 128
        costs = {}
        visited = set()
        print(i, p, "start", file=sys.stderr, flush=True)
        with session(runner, api, p, probes) as (seen, mod):
            for k in order:
                n = cold.depth(k)
                with clocked(mod, n, p, n not in visited) as ms:
                    row, _ = pf.first(
                        runner,
                        api,
                        inputs[k],
                        n,
                        k,
                        tmp,
                        verify_launches=partial(rows.jobs, width=width),
                    )
                costs[k] = ms
                visited.add(n)
                row["text"] = cold.public.digest(
                    cold.text_bytes(tok, [row["id"]]).encode()
                )
            if not d["policy"]:
                d["prompt"] = tmp["prompt"]
            check(d["prompt"] == tmp["prompt"], "Changed routes, scores or state")
            print(
                i, p, "proof", ev.fingerprint(d["prompt"]), file=sys.stderr, flush=True
            )
            ticks = []
            for k in order:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                output, _ = runner.generate(inputs[k], 1)
                torch.cuda.synchronize()
                ticks.append([k, *output, perf_counter_ns() - start])
            http = cold.run_http(runner, tok, work, order[::-1])
        d["policy"].append(
            {
                "name": p,
                "launches": seen,
                "probes": probes,
                "proof": ev.fingerprint(tmp),
                "events": tmp["events"],
                "ticks": ticks,
                "http": http,
                "heads_ms": costs,
            }
        )
        print(
            i,
            p,
            [round(v["chunks"][0] / 1e6, 2) for v in http["clients"]],
            file=sys.stderr,
            flush=True,
        )


def trace(d, i, parent):
    order = cold.sequence(i)
    prompt = d["prompt"]
    check(
        d["selected"] == options(i)[-1]
        and d["arm"] == parent["arm"]
        and d["tokenizer"] == cold.VOCAB
        and not d["events"]
        and prompt == parent["prompt"],
        "Changed CLI or model state",
    )
    check(len(d["policy"]) == len(POLICIES), "Missing measurements")
    clocks = {}
    for row, p in zip(d["policy"], policies(i), strict=True):
        width = 64 if p == "grouped64" else 128
        check(
            row["name"] == p
            and row["launches"] == counts(p)
            and row["proof"]
            == ev.fingerprint(
                {"prompt": prompt, "arm": d["arm"], "events": row["events"]}
            ),
            "Wrong dispatch",
        )
        check(
            [x["tokens"] for x in row["probes"]]
            == list(dict.fromkeys(map(cold.depth, order)))
            and all(cold.positive(x["ns"]) for x in row["probes"]),
            "Missing length checks",
        )
        check(
            set(row["events"]) == set(row["heads_ms"]) == set(order),
            "Unexpected inputs",
        )
        times = {
            "device": {},
            "heads": {},
            "http": cold.verify_http(row["http"], order[::-1], prompt),
        }
        for (key, token, ns), k in zip(row["ticks"], order, strict=True):
            check(
                key == k
                and type(token) is int
                and token == prompt[k]["id"]
                and cold.positive(ns),
                "Changed direct request",
            )
            times["device"][k] = ns
            check(
                rows.jobs(row["events"][k], cold.depth(k), d["arm"], width=width)
                == parent["events"][k],
                "Changed experts",
            )
            costs = row["heads_ms"][k]
            check(
                type(costs) is list
                and len(costs) == 80
                and all(
                    type(t) is float and math.isfinite(t) and 0 < t < 1000
                    for t in costs
                ),
                "Incomplete head times",
            )
            times["heads"][k] = round(1e6 * sum(costs))
        clocks[p] = times
    return {"clocks": clocks, "proof": ev.fingerprint(prompt)}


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
        options=options(i),
        sources=SOURCES,
        cli_reference=control["prompt"],
    )
    row = trace(d, i, prior)
    return common, row | {k: anchor[k] for k in ("cache_elements", "vocabulary_values")}


def timing(group, n, boundary):
    keys = [k for k in cold.INPUTS if cold.depth(k) == n]
    times = {
        p: [[r["clocks"][p][boundary][k] for k in keys] for r in group]
        for p in POLICIES
    }
    flat = {p: [v for batch in records for v in batch] for p, records in times.items()}

    def ratio(ref, values):
        pairs = [a / b for a, b in zip(flat[ref], values, strict=True)]
        return {
            "ratio": sum(flat[ref]) / sum(values),
            "wins": sum(v > 1 for v in pairs),
            "paired": pairs,
        }

    out = {}
    for p, values in flat.items():
        check(
            len(values) == 6 and all(cold.positive(t) for t in values),
            "Incomplete timings",
        )
        out[p] = {
            "median_ms": median(values) / 1e6,
            "process_ms": [median(part) / 1e6 for part in times[p]],
            "range_ms": [min(values) / 1e6, max(values) / 1e6],
            "grouped64": ratio("grouped64", values),
            "rows32": ratio("rows32", values),
        }
        if boundary != "heads":
            out[p]["median_tps"] = median(n * 1e9 / v for v in values)
    return out


def compare(records):
    check(set(records) == set(panels.INDICES), "Missing workers")
    result = {}
    for name, indices in (("bf16", (3, 4)), ("w3", (0, 7))):
        a, b = group = [records[i] for i in indices]
        meta = {k: a[k] for k in ("proof", "vocabulary_values", "cache_elements")}
        check(meta == {k: b[k] for k in meta}, "Changed model evidence")
        result[name] = meta | {
            "first": {
                str(n): {s: timing(group, n, s) for s in ("device", "http", "heads")}
                for n in cold.DEPTHS
            }
        }
    return result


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
            options=options(a.measure),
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
    check(summary == ev.read(path), "Stale head projection summary")
    print(summary)


if __name__ == "__main__":
    main()
