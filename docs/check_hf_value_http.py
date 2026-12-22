"""Time 128-row Qwen4 prefill from CUDA inputs and the first streamed HTTP chunk."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_token_rows as rows
import check_hf_value_answers as answers
from check_hf_token_rows import check, cold, ev, panels, pf

OUT = cold.OUT.with_name("hf-value-http")
DRIVERS = tuple(
    dict.fromkeys((*rows.DRIVERS, *answers.DRIVERS, Path(__file__).resolve()))
)
SOURCES = rows.SOURCES | answers.SOURCES
OPTIONS = answers.OPTIONS
POLICIES = answers.POLICIES


def counts(policy):
    calls = cold.counts("both", 4)
    for family in ("bands", "pairs"):
        key = "attend_" + family
        if policy == "values8":
            calls[key + "8"] = calls.pop(key)
        else:
            check(policy == "auto", "Unexpected value panel")
    return calls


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
    for policy in answers.policies(i):
        probes = []
        tmp = {"prompt": {}, "events": {}, "arm": d["arm"]}
        print(i, policy, "start", file=sys.stderr, flush=True)
        with (
            panels.session(runner, "both", probes) as seen,
            runner.attention.pipelined_qsa(
                skip_empty=True, grouped=True, prompt_tiles=policy
            ) as qsa,
            api.front._projection_rows(128, 128),
        ):
            for k in order:
                row, _ = pf.first(
                    runner,
                    api,
                    inputs[k],
                    cold.depth(k),
                    k,
                    tmp,
                    verify_launches=partial(rows.jobs, width=128),
                )
                row["text"] = cold.public.digest(
                    cold.text_bytes(tok, [row["id"]]).encode()
                )
            if not d["policy"]:
                d["prompt"] = tmp["prompt"]
                d["events"] = tmp["events"]
            check(
                tmp["prompt"] == d["prompt"] and tmp["events"] == d["events"],
                "Changed first-token state",
            )
            print(
                i, policy, "verified", ev.fingerprint(tmp), file=sys.stderr, flush=True
            )
            ticks = []
            for k in order:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                output, _ = runner.generate(inputs[k], 1)
                torch.cuda.synchronize()
                ticks.append([k, *output, perf_counter_ns() - start])
            http = [
                cold.run_http(runner, tok, work, keys) for keys in (order[::-1], order)
            ]
        check(
            not set(qsa).intersection(seen)
            and dict(seen | dict(qsa)) == counts(policy),
            "Incomplete dispatch",
        )
        d["policy"].append(
            {
                "policy": policy,
                "launches": seen | dict(qsa),
                "probes": probes,
                "proof": ev.fingerprint(tmp),
                "ticks": ticks,
                "http": http,
            }
        )
        print(
            i,
            policy,
            "HTTP ms",
            [
                [round(x["chunks"][0] / 1e6, 2) for x in trial["clients"]]
                for trial in http
            ],
            file=sys.stderr,
            flush=True,
        )


def trace(d, i, parent):
    order = cold.sequence(i)
    p = d["prompt"]
    check(
        d["arm"] == parent["arm"]
        and d["tokenizer"] == cold.VOCAB
        and p == parent["prompt"]
        and set(d["events"]) == set(order),
        "Changed model or prompt",
    )
    for k in order:
        check(
            rows.jobs(d["events"][k], cold.depth(k), d["arm"], width=128)
            == parent["events"][k],
            "Wrong expert launches",
        )
    proof = ev.fingerprint({k: d[k] for k in ("prompt", "events", "arm")})
    clocks = {}
    check(len(d["policy"]) == 2, "Missing arm")
    for row, policy in zip(d["policy"], answers.policies(i), strict=True):
        check(
            row["policy"] == policy
            and row["proof"] == proof
            and row["launches"] == counts(policy),
            "Wrong dispatch",
        )
        check(
            [x["tokens"] for x in row["probes"]]
            == list(dict.fromkeys(map(cold.depth, order)))
            and all(cold.positive(x["ns"]) for x in row["probes"]),
            "Missing shape qualification",
        )
        device = {}
        for (key, token, ns), k in zip(row["ticks"], order, strict=True):
            check(
                key == k
                and type(token) is int
                and token == p[k]["id"]
                and cold.positive(ns),
                "Invalid clock or output",
            )
            device[k] = ns
        check(len(row["http"]) == 2, "Incomplete HTTP repetitions")
        http = [
            cold.verify_http(trial, keys, p)
            for trial, keys in zip(row["http"], (order[::-1], order), strict=True)
        ]
        clocks[policy] = {"device": [device], "http": http}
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
        options=OPTIONS,
        sources=SOURCES,
        cli_reference=control["prompt"],
    )
    row = trace(d, i, prior)
    return common, row | {k: anchor[k] for k in ("cache_elements", "vocabulary_values")}


def timing(group, n, boundary):
    keys = [k for k in cold.INPUTS if cold.depth(k) == n]
    batches = {
        p: [
            [trial[k] for trial in r["clocks"][p][boundary] for k in keys]
            for r in group
        ]
        for p in POLICIES
    }
    flat = {p: [t for row in records for t in row] for p, records in batches.items()}
    summary = {}
    for p, values in flat.items():
        check(
            len(values) == (12 if boundary == "http" else 6)
            and all(cold.positive(v) for v in values),
            "Incomplete run",
        )
        summary[p] = {
            "median_ms": median(values) / 1e6,
            "median_tps": median(n * 1e9 / v for v in values),
            "process_ms": [median(batch) / 1e6 for batch in batches[p]],
            "range_ms": [min(values) / 1e6, max(values) / 1e6],
        }
    a, b = (flat[p] for p in POLICIES)
    ratio = [x / y for x, y in zip(a, b, strict=True)]
    return summary | {
        "ratio": sum(a) / sum(b),
        "wins": sum(r > 1 for r in ratio),
        "paired": ratio,
    }


def compare(records):
    check(set(records) == set(panels.INDICES), "Missing workers")
    result = {}
    for name, indices in (("bf16", (3, 4)), ("w3", (0, 7))):
        a, b = group = [records[i] for i in indices]
        meta = {k: a[k] for k in ("proof", "vocabulary_values", "cache_elements")}
        check(meta == {k: b[k] for k in meta}, "Changed model evidence")
        result[name] = meta | {
            "first": {
                str(n): {s: timing(group, n, s) for s in ("device", "http")}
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
            options=OPTIONS,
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
    check(summary == ev.read(path), "Stale first-token summary")
    print(summary)


if __name__ == "__main__":
    main()
