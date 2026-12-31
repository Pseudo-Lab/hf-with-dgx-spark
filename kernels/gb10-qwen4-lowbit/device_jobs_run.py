"""Compare two host-synchronized controls and one GPU-scheduled Qwen4 prefill."""

import argparse
import copy
import importlib
from pathlib import Path
from unittest.mock import patch

import kernels
import torch

import accelerated
import accuracy
import device_jobs_check as check
import evidence as ev
import expert_run
import prefill_latency as trial
import prefill_latency_check as prior
import record as r
import retrieval_check
import study


@torch.no_grad()
def dispatch(weights, previous):
    old = previous.qualify(weights[0].low.device, paired=True)
    ev.check(old is not None, "Missing previous build")
    current = {w: w.grouped for w in weights}
    earlier = {}
    for w in weights:
        ev.check(w.paired, "Missing paired-expert storage")
        other = copy.copy(w)
        other.binding = old
        earlier[w] = previous.Exponents.grouped.__get__(other)
    return {"original": earlier, "guarded": current, "device": current}


def sample(runner, x, n, ref, i, cls, calls, key, api):
    checks = []
    enabled = key == "device"
    original = api.front._check_pending

    def observe(pending):
        result = original(pending)
        if result is not None:
            checks.append(result)
        return result

    with (
        api.front.device_plan(enabled),
        api.front.observe() as hits,
        patch.object(api.front, "_check_pending", observe),
    ):
        obs, jobs = trial.sample(runner, x, n, ref, i, cls.Exponents, calls[key])
    repeats = 2 if i is None else 1
    transfers = hits.count("job_transfer")
    ev.check(
        transfers == (1 if enabled else 40) * repeats
        and hits.count("device_jobs") == int(enabled) * repeats * 40,
        "Different dispatch or job-count transfer count",
    )
    if enabled:
        ev.check(
            len(checks) == (2 if i is None else 1)
            and all(group == checks[0] for group in checks),
            "Incomplete or different deferred checks",
        )
        bounds = list(api.kernels._job_limits(x.input_ids.numel() * 8))
        ev.check(jobs == [bounds] * 40, "Wrong launch sizes")
        return obs, checks[0], transfers // repeats
    ev.check(not checks, "Synchronous control was deferred")
    return obs, jobs, transfers // repeats


def compare(a, data, reference, control):
    api, att, rms = [kernels.get_local_kernel(p / "build") for p in prior.PACKAGES]
    previous = kernels.get_local_kernel(a.previous / "build")
    ev.check(api is not previous, "Expected independent packages")
    data["previous"] = study.experiment.check_build(a.previous)
    check.builds(data)
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_paired_experts=True, rust_attn_proj=True)
    cls = importlib.import_module(api.__name__ + ".exponent")
    old = importlib.import_module(previous.__name__ + ".exponent")
    weights = [
        w
        for layer in model.model.language_model.layers
        for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]
    data["pairs"] = expert_run.paired_counts(model, True)
    data["experts"] = sum(w.nbytes for w in weights)
    calls = dispatch(weights, old)
    accelerated.release()
    print("Prepared", data["experts"], flush=True)
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            accelerated=True,
            router=True,
            rust_gate_kv=True,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            capacity=prior.CAPACITY,
        ) as runner,
    ):
        for i, ((name, x, n), ref) in enumerate(
            zip(trial.prompts(a.root), reference["rows"], strict=True)
        ):
            ev.check(
                name == ref["name"]
                and accuracy.digest(x.input_ids[0].tolist()) == ref["inputs"],
                "Wrong prompt",
            )
            row = {
                "name": name,
                "proof": [],
                "timed": [],
                "barriers": [],
                "limits": list(api.kernels._job_limits(x.input_ids.numel() * 8)),
            }
            for key in check.METHODS:
                proof, jobs, _ = sample(runner, x, n, ref, None, cls, calls, key, api)
                if "jobs" in row:
                    study.equal(jobs, row["jobs"], "Changed route")
                row["jobs"] = jobs
                row["proof"].append(dict(method=key, **proof))
            row["before"] = r.hardware()
            for j, key in enumerate(prior.order(i, check.METHODS)):
                obs, jobs, barriers = sample(runner, x, n, ref, j, cls, calls, key, api)
                study.equal(jobs, row["jobs"], "Changed route")
                row["barriers"].append(barriers)
                row["timed"].append(dict(method=key, **obs))
                print(name, j, key, round(obs["ttft_ms"], 3), flush=True)
            row["after"] = r.hardware()
            data["rows"].append(row)
    del runner, calls, weights
    accelerated.release()
    data["weights"] = expert_run.verify(api, model, a, control)


def run(a):
    path = a.folder / "device-jobs.json"
    ev.check(not path.exists(), "Select a folder without a device measurement")
    r.setup()
    base = ev.read(a.records / "reference.json")
    control = ev.read(a.records / "lossless-plus.json")
    ev.validate(control, base)
    refs = ev.read(a.folder / "reference.json")
    model = ev.read(a.folder / "model.json")
    prior.report(model, refs, base, control, True)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        reference=refs["verified"],
        study=model["verified"],
        build={p.name: study.experiment.check_build(p) for p in prior.PACKAGES},
        rows=[],
    )
    compare(a, data, refs, control)
    data["verified"] = ev.fingerprint(data)
    print(check.report(data, refs, model, base, control, True))
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--previous",
        type=Path,
        required=True,
        help="Lowbit package at " + check.PREVIOUS,
    )
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
