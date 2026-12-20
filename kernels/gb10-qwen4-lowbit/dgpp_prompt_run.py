"""Replay eight DGPP requests with shared prompt work, holding decode fixed."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import dgpp_http_run as base
import dgpp_prompt_check as check
import evidence as ev
import torch


def choose(worker, profile, name):
    width, mode = check.plan(profile, name)
    worker.set_prefill_group(width, projections=mode)


def collect(worker, runner, tok, x, strings, d, old):
    front = import_module(type(worker).__module__).front
    profile = d["profile"]
    d["plans"] = []
    # Keep cache/logit checks, per-plan qualification and warmup out of the clocks.
    for name in check.plans(profile):
        choose(worker, profile, name)
        for idx in (0, 1):
            keys = check.http.keys(idx)
            prompts = [x[key].input_ids.clone() for key in keys]
            with front.observe() as hits:
                rows = list(worker._prefill(prompts))
            calls = dict(Counter(k for k in hits if k in check.JOBS))
            ev.check(calls == check.jobs(profile, name), "Wrong prompt kernels")
            worker._check_inputs(prompts, rows)
            del rows
            ns = []
            for _ in range(check.REPEATS):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                result = list(worker._prefill(prompts))
                torch.cuda.synchronize()
                ns.append(perf_counter_ns() - start)
                del result
            d["plans"].append({"name": name, "order": idx, "calls": calls, "ns": ns})
            print("prefill", name, idx, [round(v / 1e6, 2) for v in ns], flush=True)
            if name in check.HTTP:
                replay = base.previous.common.replay(
                    worker, tok, x, keys, spec=check.http.slots
                )
                digest = ev.fingerprint(replay)
                ev.check(digest == ev.fingerprint(old["runs"][idx]), "Changed decode")
                d["checked"].append([name, idx, digest])
    # Cyclic execution keeps client order matched between variants.
    live = None
    for name, idx in check.WARM + check.ORDER:
        if live != name:
            choose(worker, profile, name)
            live = name
        sample = base.request(worker, runner, tok, strings, idx)
        stats = check.http.response(sample, idx, old)
        d["requests"].append({"name": name, "sample": sample})
        print(
            "HTTP",
            name,
            idx,
            round(stats["tps"], 2),
            round(stats["first_ms"], 2),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder", "peer"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--profile", choices=check.http.PROFILES, required=True)
    base.run(ap.parse_args(), suite=check, collect=collect)
