"""Measure direct DeltaNet outputs during whole-model Qwen4 mixed prompt ingestion."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import dgpp_http_run as base
import evidence as ev
import flat_cohort_check as check
import ragged_cohort_run as prior
import torch

previous = check.previous


def serial(api, att, rms, model, tok, x, strings, d, old):
    prior.serial(api, att, rms, model, tok, x, strings, d, old)
    ev.check(
        ev.fingerprint(d["serial"]) == ev.fingerprint(old["serial"]),
        "Different independent answers or cache",
    )


def timed(worker, inputs):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    rows = list(worker._prefill(inputs))
    torch.cuda.synchronize()
    ns = perf_counter_ns() - start
    del rows
    return {"ns": ns}


def blocks(worker, inputs, chunk, mode):
    events = []
    run = chunk.run

    def clock(*args, **kwargs):
        ev.check(
            kwargs.get("flat", False) == mode.startswith("flat"),
            "Changed output policy",
        )
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        y = run(*args, **kwargs)
        end.record()
        events.append((start, end))
        return y

    with patch.object(chunk, "run", clock):
        rows = list(worker._prefill(inputs))
        torch.cuda.synchronize()
    del rows
    return {"ms": [a.elapsed_time(b) for a, b in events]}


def collect(worker, runner, tok, x, strings, d, old):
    f = import_module(type(worker).__module__).front
    chunk = import_module(f.__package__ + ".prefill_chunk")
    bindings = {}
    for mode in check.MODES:
        width, projection = check.plan(d["profile"], mode)
        worker.set_prefill_group(width, projections=projection)
        bindings[mode] = worker._prompt_plan
        for idx in (0, 1):
            keys = previous.http.keys(idx)
            inputs = [x[k].input_ids.clone() for k in keys]
            with f.observe() as calls:
                rows = list(worker._prefill(inputs))
            hits = dict(
                Counter(
                    k
                    for k in calls
                    if k in (*previous.prompts.JOBS, "prompt_rows", "prompt_flat")
                )
            )
            ev.check(hits == check.jobs(mode), f"Changed prompt launches {hits}")
            worker._check_inputs(inputs, rows)
            del rows
            sample = base.previous.common.replay(worker, tok, x, keys, spec=previous)
            for k, proof in zip(keys, sample["proofs"], strict=True):
                ev.check(
                    ev.fingerprint(proof) == ev.fingerprint(d["serial"][k]),
                    "Changed output for " + k,
                )
            d["checked"].append(
                {
                    "mode": mode,
                    "order": idx,
                    "calls": hits,
                    "proof": ev.fingerprint(sample),
                    "commits": sample["commits"],
                }
            )
            print("equal", mode, idx, hits, flush=True)
    for phase in check.PHASES:
        d[phase] = []
        for mode, idx in check.order():
            worker._prompt_plan = bindings[mode]
            inputs = [x[k].input_ids.clone() for k in previous.http.keys(idx)]
            stats = (
                timed(worker, inputs)
                if phase == "prefill"
                else blocks(worker, inputs, chunk, mode)
            )
            d[phase].append({"mode": mode, "order": idx, **stats})
        print("clock", phase, check.times(d[phase], phase), flush=True)
    worker.set_prefill_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder", "peer"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--profile", choices=check.PROFILES, required=True)
    base.run(ap.parse_args(), suite=check, collect=collect, before_draft=serial)
