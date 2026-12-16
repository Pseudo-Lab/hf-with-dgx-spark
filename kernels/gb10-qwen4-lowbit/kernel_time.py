"""Measure CUDA time through the first token and in subsequent Qwen4 decoding.

Run with a local Qwen4 snapshot and four built kernels. Temporary Kineto
traces can include host paths and must stay local. Only totals by symbol
and reference digests are exported. See kernel_time_check.py.
"""

import argparse
import gc
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import torch
from kernels import get_local_kernel
from transformers import AutoTokenizer

import accelerated
import evidence as ev
import kernel_time_check as audit
import record as r
import study


def symbol(raw):
    # Keep stable short names for the parts being attributed. Collapse
    # long C++ template arguments, paths and unstable suffixes elsewhere.
    name = raw.split("(")[0].strip()
    if re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,94}", name):
        return name
    for marker in ("cutlass::", "at::", "cub::", "cublas", "fmha"):
        if marker in name:
            return "other_" + marker.strip(":")
    return "other_kernel"


class Window:
    def __init__(self, initial):
        self.prefill = initial
        self.steps = 0
        self.running = False
        self.p = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        )

    def put(self, value):
        ev.check(self.steps == 0 or value.numel() == 1, "Missing token boundary")
        if self.steps == 1:
            torch.cuda.synchronize()
            if self.prefill:
                self.finish()
            else:
                self.p.start()
                self.running = True
        self.steps += 1

    def end(self):
        pass

    def finish(self):
        torch.cuda.synchronize()
        if self.running:
            self.p.stop()
            self.running = False

    def call(self, runner, ids, length):
        if self.prefill:
            torch.cuda.synchronize()
            self.p.start()
            self.running = True
        try:
            result = runner.generate(ids, length, fixed=True, streamer=self)
        finally:
            self.finish()
        ev.check(self.steps == length + 1, "Missing token event")
        return result

    def aggregate(self, work):
        with tempfile.TemporaryDirectory(dir=work) as d:
            path = Path(d) / "trace.json"
            self.p.export_chrome_trace(str(path))
            events = json.loads(path.read_bytes(), parse_float=Decimal)["traceEvents"]
        durations, counts = Counter(), Counter()
        for event in events:
            if event.get("cat") != "kernel":
                continue
            key = symbol(event["name"])
            ns = event["dur"] * 1000
            ev.check(ns == int(ns) and ns >= 0, "Unexpected trace resolution")
            durations[key] += int(ns)
            counts[key] += 1
        ev.check(counts.total() > 500, "CUDA profiling unavailable")
        return {
            "calls": counts.total(),
            "kernel_ns": durations.total(),
            "by_name": {k: [counts[k], durations[k]] for k in sorted(counts)},
        }


def decisions(runner):
    return [list(c or []) for c in (runner.checked, runner.drafted, runner.accepted)]


def profile(runner, tok, control, work):
    full = r.runner_stamp(runner, tok)
    study.equal(full, control["traces"], "Changed raw scores, state or output")
    cases = {}
    for name, x in r.inputs(tok).items():
        count = 128
        ids, _ = r.stream_runner(runner, x, count)
        ev.check(ids == full[name]["output"], "Warmup changed IDs")
        plan = decisions(runner)
        row = {"decisions": plan}
        for phase in ("prefill", "decode"):
            window = Window(phase == "prefill")
            traced, logits = window.call(runner, x.input_ids, count)
            ev.check(
                not logits and ids == traced and decisions(runner) == plan,
                "CUDA profiling changed trajectory",
            )
            rec = window.aggregate(work)
            rec.update(
                ids=ev.fingerprint(traced), plan=ev.fingerprint(decisions(runner))
            )
            row[phase] = rec
            print(name, phase, rec["calls"], rec["kernel_ns"], flush=True)
            del window
            gc.collect()
        cases[name] = row
    return {"trace": ev.fingerprint(full), "cases": cases}


def benchmark(a):
    ev.check(not a.out.exists(), "Choose a new output file")
    control = audit.reference()
    r.setup()
    packages = a.packages.resolve()
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=audit.HERE, text=True
    ).strip()
    data = r.environment([audit.HERE / p for p in audit.SOURCES])
    data.update(
        commit=rev,
        packages={
            k: study.experiment.check_build(packages / k) for k in audit.PACKAGES
        },
    )
    audit.environment(data, control, True)
    api, att, rms, binary = [
        get_local_kernel(packages / k / "build") for k in audit.PACKAGES
    ]
    root = a.model.resolve()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = api.load_lossless(root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    print("Loaded full model", flush=True)
    results = {}
    for tag in ("mtp7", "greedy"):
        draft = (
            api.load_mtp(
                root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
            )
            if tag == "mtp7"
            else None
        )
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                draft=draft,
                screen_head=True,
                screen_bits=4,
                retain_prefill=True,
                rust_gate_kv=True,
                capacity=2048,
            ) as runner,
        ):
            print(tag, flush=True)
            results[tag] = profile(runner, tok, control, a.out.parent)
        del runner, draft
        accelerated.release()
    with a.out.open("x") as f:
        json.dump({"env": data, "profiles": results}, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--packages", type=Path, default=audit.HERE.parent)
    os.environ["HF_HUB_OFFLINE"] = "1"
    benchmark(p.parse_args())
