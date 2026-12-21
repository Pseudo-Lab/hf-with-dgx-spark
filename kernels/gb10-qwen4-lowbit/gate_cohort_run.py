"""Measure two DeltaNet gate projections during whole-model Qwen4 mixed prompt ingestion."""

import argparse
import hashlib
from collections import Counter
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import dgpp_http_run as base
import evidence as ev
import gate_cohort_check as check
import ragged_cohort_run as prior
import torch

previous = check.previous


def serial(api, att, rms, model, tok, x, strings, d, old):
    check.check_sources(d["sources"], old["prior"]["sources"])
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


def inspect(worker, inputs, cls):
    layers = []
    run = cls._coefficients

    def tap(self, op, values, packed, plan):
        g, beta = run(self, op, values, packed, plan)
        ev.check(
            g.dtype == torch.float32
            and beta.dtype == torch.bfloat16
            and g.shape == beta.shape == (1, packed.size(1), 32),
            "Bad coefficient pair",
        )
        layers.append((op.layer_idx, g.clone(), beta.clone()))
        return g, beta

    with patch.object(cls, "_coefficients", tap):
        rows = list(worker._prefill(inputs))

    def sha(x):
        return hashlib.sha256(
            x.contiguous().view(torch.uint8).cpu().numpy()
        ).hexdigest()

    data = [
        {"layer": i, "tokens": g.size(1), "decay": sha(g), "beta": sha(b)}
        for i, g, b in layers
    ]
    return rows, data


def blocks(worker, inputs, cls):
    events = []
    run = cls._coefficients

    def clock(*args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        y = run(*args, **kwargs)
        end.record()
        events.append((start, end))
        return y

    with patch.object(cls, "_coefficients", clock):
        rows = list(worker._prefill(inputs))
        torch.cuda.synchronize()
    del rows
    return {"ms": [a.elapsed_time(b) for a, b in events]}


def collect(worker, runner, tok, x, strings, d, old):
    f = import_module(type(worker).__module__).front
    cls = import_module(f.__package__ + ".prefill_join").Projections
    anchors = {}
    bindings = {}
    for mode in check.MODES:
        width, projection, coefficients = check.plan(d["profile"], mode)
        worker.set_prefill_group(
            width, projections=projection, coefficients=coefficients
        )
        bindings[mode] = worker._prompt_plan
        pair = worker._prompt_plan[1].pair
        size = pair.table_bytes if pair else 0
        ev.check(size == check.table_bytes(mode[:-1]), "Unexpected table size")
        for idx in (0, 1):
            keys = previous.http.keys(idx)
            inputs = [x[k].input_ids.clone() for k in keys]
            with f.observe() as calls:
                rows, layers = inspect(worker, inputs, cls)
            check.proof(layers, mode, idx, anchors)
            hits = dict(
                Counter(
                    k
                    for k in calls
                    if k
                    in (
                        *previous.prompts.JOBS,
                        "prompt_rows",
                        "prompt_flat",
                        "prompt_gate",
                        "prompt_rates",
                        "prompt_decay",
                    )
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
                    "coefficients": layers,
                    "table_bytes": size,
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
                else blocks(worker, inputs, cls)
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
