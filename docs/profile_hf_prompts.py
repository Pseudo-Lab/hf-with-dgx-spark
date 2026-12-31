"""Attribute prompt graph latency at fixed input, weights, routes and outputs.

Measure in fresh processes. Retain only aggregate kernel events, never raw
traces with filesystem paths. All recorded timings are inside a profiler.
"""

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_route_graphs as graphs

ev, pf = graphs.ev, graphs.pf
OUT = graphs.OUT.with_name("hf-prompt-profile")
DRIVERS = (*graphs.DRIVERS, Path(__file__).resolve())
SOURCES = graphs.MIX_SOURCES | {"kernel_time.py"}
LENGTHS = (256, 512, 2048)
WORKERS = (0, 3)


def schedule(i):
    ev.check(type(i) is int and i in WORKERS, "Expected one profile per precision")
    return (
        ("direct", "graph", "graph", "direct")
        if i == 0
        else ("graph", "direct", "direct", "graph")
    )


def collect(profile):
    import kernel_time

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        profile.export_chrome_trace(str(path))
        items = json.loads(path.read_bytes(), parse_float=Decimal)["traceEvents"]

    counts, times = Counter(), Counter()
    for item in items:
        if item.get("cat") != "kernel":
            continue
        name = kernel_time.symbol(item["name"])
        ns = item["dur"] * 1000
        ev.check(ns == int(ns) and ns >= 0, "Invalid kernel time")
        counts[name] += 1
        times[name] += int(ns)
    return {
        "calls": counts.total(),
        "kernel_ns": times.total(),
        "by_name": {k: [counts[k], times[k]] for k in sorted(counts)},
    }


def check_events(p):
    def valid(n):
        return type(n) is int and 0 < n < 2**48

    ev.check(
        set(p) == {"calls", "kernel_ns", "by_name"}
        and valid(p["calls"])
        and p["calls"] > 500
        and valid(p["kernel_ns"])
        and type(p["by_name"]) is dict,
        "Missing kernel events",
    )
    for name, items in p["by_name"].items():
        ev.check(
            re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]{0,94}", name)
            and type(items) is list
            and len(items) == 2
            and valid(items[0])
            and type(items[1]) is int
            and 0 <= items[1] < 2**48,
            "Invalid aggregate",
        )
    for j, key in enumerate(("calls", "kernel_ns")):
        ev.check(
            sum(s[j] for s in p["by_name"].values()) == p[key], "Wrong kernel total"
        )


def compare(entries, i):
    ev.check([e["policy"] for e in entries] == list(schedule(i)), "Wrong profile order")
    sums, counts = {}, {}
    for e in entries:
        p = e["profile"]
        check_events(p)
        a = e["policy"]
        calls = {k: v[0] for k, v in p["by_name"].items()}
        ev.check(
            counts.setdefault(a, calls) == calls, "Changed kernels on the same prompt"
        )
        sums.setdefault(a, Counter()).update({k: v[1] for k, v in p["by_name"].items()})
    direct, graph = sums["direct"], sums["graph"]
    names = sorted(set(direct) | set(graph))
    return {
        "direct_ns": direct.total() / 2,
        "graph_ns": graph.total() / 2,
        "delta_ns": {k: (graph[k] - direct[k]) / 2 for k in names},
        "changed_calls": {
            k: [counts["direct"].get(k, 0), counts["graph"].get(k, 0)]
            for k in names
            if counts["direct"].get(k) != counts["graph"].get(k)
        },
    }


def audit(d, inputs, i, git):
    prior = ev.read(inputs / graphs.MIX_OUT.name / pf.filename(i))
    graphs.audit(prior, inputs, i, git, mix=True)
    prompt = ev.read(inputs / "hf-prompt-routes" / pf.filename(i))["prompt"]
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=graphs.OPTIONS,
        sources=SOURCES,
        cli_reference=prompt,
    )
    ev.check(
        d["previous"] == prior["verified"]
        and d["cli"] == prior["cli"]
        and all(d["sources"][k] == v for k, v in prior["sources"].items()),
        "Changed command, package sources or anchor",
    )
    keys = {f"prefix{n}" for n in LENGTHS}
    ev.check(
        set(d["prompt"]) == keys
        and set(d["events"]) == keys
        and not any((d["calls"], d["answer"], d["complete"])),
        "Incomplete profile panel",
    )
    table = {}
    for key in sorted(keys):
        want = prior["graphs"][key]["proof"]["a"]
        ev.check(
            d["prompt"][key] == want
            and all(e["id"] == want["id"] for e in d["events"][key]),
            "Profile changed replay or output",
        )
        table[key] = compare(d["events"][key], i)
    return common, table


def probe(runner, tok, buf, d, raw, ref, targets, *, inputs):
    import torch

    i = d["index"]
    prior = ev.read(inputs / graphs.MIX_OUT.name / pf.filename(i))
    d["previous"] = prior["verified"]
    ev.check(set(runner._prefill_graphs) == {38}, "Missing CLI graph")
    runner.clear_prefill_graphs()
    api = pf.setup(runner, buf, d)
    for n in LENGTHS:
        key = f"prefix{n}"
        source = torch.tensor([raw["pp1"][:n]], device="cuda", dtype=torch.long)
        runner.prepare_prefill(n)
        plan = runner._prefill_graphs.pop(n)
        goal = prior["graphs"][key]["proof"]["a"]
        proof = graphs.replay_proof(
            api, runner, plan, source, prior["prompt"][key], goal["control"]
        )
        ev.check(proof == goal, "First replay differs")
        d["prompt"][key] = proof
        rows = d["events"][key] = []
        for policy in schedule(i):
            with graphs.select(runner, plan, policy):
                ids, _ = runner.generate(source, 1)
                ev.check(ids == [goal["id"]], "Changed warm-up token")
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as trace:
                    ids, _ = runner.generate(source, 1)
                    torch.cuda.synchronize()
            ev.check(ids == [goal["id"]], "Changed profiled token")
            p = collect(trace)
            check_events(p)
            rows.append({"policy": policy, "id": ids[0], "profile": p})
            print(i, n, policy, p["calls"], p["kernel_ns"], file=sys.stderr, flush=True)
        compare(rows, i)
        del plan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", type=int, choices=WORKERS)
    ap.add_argument("--folder", type=Path, default=OUT)
    ap.add_argument("--inputs", type=Path, default=OUT.parent)
    ap.add_argument("--git", action="store_true")
    ap.add_argument("--write", action="store_true")
    for k in ("root", "cached", "fixtures"):
        ap.add_argument("--" + k, type=Path)
    a = ap.parse_args()
    if a.measure is not None:
        return pf.measure(
            a,
            probe=partial(probe, inputs=a.inputs),
            validate=audit,
            drivers=DRIVERS,
            options=graphs.OPTIONS,
            sources=SOURCES,
        )
    common = None
    result = {}
    for i in WORKERS:
        d = ev.read(a.folder / pf.filename(i))
        c, table = audit(d, a.inputs, i, a.git)
        if common is None:
            common = c
        ev.check(common == c, "Changed kernel builds")
        result[d["mode"]] = table
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(target) == result, "Changed attribution")
    for mode, table in result.items():
        for key, q in table.items():
            print(mode, key, q["direct_ns"], q["graph_ns"], len(q["changed_calls"]))


if __name__ == "__main__":
    main()
