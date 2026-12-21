"""Attribute two real 8K and 32K cold prefill schedules on the pinned GB10.

Measure individual CUDA kernel durations only. Do not convert profiler sums
to client latency or generation throughput. Never retain raw profiler traces.
"""

import argparse
import json
import sys
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_token_rows as rows
import profile_hf_prompts as prof
from check_hf_token_rows import check, cold, ev, panels, pf

OUT = rows.OUT.with_name("hf-long-profile")
DRIVERS = (*rows.DRIVERS, Path(prof.__file__).resolve(), Path(__file__).resolve())
SOURCES = rows.SOURCES | {"kernel_time.py"}
WORKERS = (0, 3)
KEYS = ("8192-1", "32768-1")


def order(i):
    check(type(i) is int and i in WORKERS, "Wrong profile")
    return (64, 128) if i == 0 else (128, 64)


def clock(runner, source, token):
    import torch

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        ids, _ = runner.generate(source, 1)
        torch.cuda.synchronize()
    check(ids == [token], "Changed profiled token")
    out = prof.collect(trace)
    prof.check_events(out)
    return {"id": ids[0], "cost": out}


def exercise(runner, tok, buf, d, raw, ref, targets, *, unit):
    import torch

    api = pf.setup(runner, buf, d)
    work = cold.prompts(tok, unit)
    i = d["index"]
    d["tokenizer"] = cold.VOCAB
    d["policy"] = []
    inputs = {
        k: torch.tensor([work[k]], device=runner.device, dtype=torch.int64)
        for k in KEYS
    }
    for w in order(i):
        probes = []
        tmp = {"prompt": {}, "events": {}, "arm": d["arm"]}
        charts = {}
        with (
            panels.session(runner, "both", probes) as seen,
            api.front._projection_rows(w, w) if w != 64 else nullcontext(),
        ):
            for key in KEYS:
                row, _ = pf.first(
                    runner,
                    api,
                    inputs[key],
                    cold.depth(key),
                    key,
                    tmp,
                    verify_launches=partial(rows.jobs, width=w),
                )
                row["text"] = cold.public.digest(
                    cold.text_bytes(tok, [row["id"]]).encode()
                )
                charts[key] = [clock(runner, inputs[key], row["id"]) for _ in range(2)]
                print(
                    i,
                    w,
                    key,
                    [z["cost"]["kernel_ns"] for z in charts[key]],
                    file=sys.stderr,
                    flush=True,
                )
        if not d["policy"]:
            d["prompt"] = tmp["prompt"]
        check(tmp["prompt"] == d["prompt"], "Different prompt proof")
        if w == 64:
            d["events"] = tmp["events"]
        d["policy"].append(
            {
                "width": w,
                "launches": dict(seen),
                "probes": probes,
                "proof": ev.fingerprint(tmp["prompt"]),
                "events": tmp["events"],
                "profiles": charts,
            }
        )


def aggregate(trials, arm, w, token, depth):
    check(
        type(depth) is int
        and depth in cold.DEPTHS
        and type(w) is int
        and w in (64, 128)
        and len(trials) == 2
        and arm in ("w3", "staged"),
        "Incomplete pair",
    )
    prefix = "w3" if arm == "w3" else "exp"
    tile = "rows128" if w == 128 else "fused_long"
    names = [f"{prefix}_{tile}_{side}" for side in ("up", "down")]
    # The panel is balanced across lengths. Each individual prompt uses
    # one tile throughout its ten attention layers.
    attention = "attend_pairs" if depth >= panels.PAIR_START else "attend_bands"
    counts = {
        names[0]: 40,
        names[1]: 40,
        "delta_scan_heads": 30,
        attention: 10,
    }
    total = Counter()
    calls = []
    for row in trials:
        p = row["cost"]
        prof.check_events(p)
        check(type(row["id"]) is int and row["id"] == token, "Changed first token")
        by = p["by_name"]
        check(
            set(by).intersection({"attend_pairs", "attend_bands"}) == {attention}
            and all(
                k in by and by[k][0] == v and by[k][1] > 0 for k, v in counts.items()
            ),
            "Missing model kernels",
        )
        total.update({k: v[1] for k, v in by.items()})
        calls.append(p["calls"])
    # CUDA kernel durations can overlap. Preserve names from both samples.
    check(total.total() > 0, "Zero duration")
    ns = total.total()
    ms = {k: t / 2e6 for k, t in total.most_common()}
    return {
        "calls": calls,
        "sum_ms": ns / 2e6,
        "expert_ms": sum(ms[k] for k in names),
        "attention_ms": ms[attention],
        "scan_ms": ms["delta_scan_heads"],
        "top": [[k, ms[k], v / ns] for k, v in total.most_common(24)],
    }


def entry(d, i, prior):
    check(
        d["tokenizer"] == cold.VOCAB
        and d["arm"] == prior["arm"]
        and d["prompt"] == {k: prior["prompt"][k] for k in KEYS}
        and d["events"] == {k: prior["events"][k] for k in KEYS},
        "Changed long-prompt proof",
    )
    result = {}
    for row, w in zip(d["policy"], order(i), strict=True):
        check(
            type(row["width"]) is int
            and row["width"] == w
            and row["proof"] == ev.fingerprint(d["prompt"])
            and row["launches"] == cold.counts("both", 1)
            and [p["tokens"] for p in row["probes"]] == list(map(cold.depth, KEYS))
            and all(cold.positive(x["ns"]) for x in row["probes"])
            and set(row["profiles"]) == set(row["events"]) == set(KEYS),
            "Different measured sequence",
        )
        result[str(w)] = {}
        for key in KEYS:
            events = rows.jobs(row["events"][key], cold.depth(key), d["arm"], width=w)
            check(events == d["events"][key], "Different schedule")
            result[str(w)][key] = aggregate(
                row["profiles"][key],
                d["arm"],
                w,
                d["prompt"][key]["id"],
                cold.depth(key),
            )
    return result


def audit(d, inputs, i, git):
    parent = ev.read(inputs / rows.OUT.name / pf.filename(i))
    rows.audit(parent, inputs, i, git)
    original = ev.read(inputs / "hf-prefill" / pf.filename(i))
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=cold.OPTIONS,
        sources=SOURCES,
        cli_reference=original["prompt"],
    )
    return common, entry(d, i, parent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=WORKERS)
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
    for i in WORKERS:
        cur, records[i] = audit(ev.read(a.folder / pf.filename(i)), a.inputs, i, a.git)
        check(common is None or cur == common, "Different builds")
        common = cur
    summary = {str(k): v for k, v in records.items()}
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
            f.write("\n")
    check(summary == ev.read(path), "Stale kernel aggregation")
    print(summary)


if __name__ == "__main__":
    main()
