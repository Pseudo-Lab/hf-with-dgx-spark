"""Measure internal CUDA intervals without changing the verified Qwen4 decisions."""

import argparse
import gc
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as check
import dflux_phase_check as audit
import dflux_run as small
import draft_tiers_run as previous
import evidence as ev
import kernel_time
import record as r
import retrieval_check
import search_check
import study


class Boundaries:
    """Time boundaries on one stream. External nodes run inside the replay."""

    def __init__(self, api, model):
        self.target = import_module(api.__name__ + ".target")
        self.flux = import_module(api.__name__ + ".dflux")
        self.head = model.lm_head
        self.events = [
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)
        ]
        self.outer = [
            [torch.cuda.Event(enable_timing=True) for _ in range(7)]
            for _ in range(check.N)
        ]
        # Avoid recording an uninitialized event at any measured boundary.
        for event in self.events:
            event.record()
        for row in self.outer:
            for event in row:
                event.record()
        torch.cuda.synchronize()

    def install(self, stack):
        linear = self.target._linear
        select = self.flux.DFlux.select
        start, end, anchor = self.events

        def score(op, x, binding=None):
            head = op is self.head and torch.cuda.is_current_stream_capturing()
            if head:
                start.record()
            result = linear(op, x, binding)
            if head:
                end.record()
            return result

        def proposals(network, z, token):
            if torch.cuda.is_current_stream_capturing():
                anchor.record()
            return select(network, z, token)

        stack.enter_context(patch.object(self.target, "_linear", score))
        stack.enter_context(patch.object(self.flux.DFlux, "select", proposals))

    def measure(self, runner, q, arm):
        predictor = runner.predictor
        block = self.target.Block
        name = "propose" if arm == "A" else "predict"
        steps = []

        # Read only completed events. The CPU already saw all the proposed
        # and selected IDs before Block.commit. No new device synchronization.
        def measure_call(obj, before, after):
            def wrapper(*args, **kwargs):
                row = self.outer[len(steps)]
                row[before].record()
                result = obj(*args, **kwargs)
                row[after].record()
                return result

            return wrapper

        def remember(*args, **kwargs):
            out = save(*args, **kwargs)
            self.outer[len(steps)][6].record()
            row = self.outer[len(steps)]
            start, end, anchor = self.events
            steps.append(
                [
                    elapsed(row[2], start),
                    elapsed(start, end),
                    elapsed(end, row[3]),
                    *(
                        [elapsed(row[0], anchor), elapsed(anchor, row[1])]
                        if arm == "C"
                        else []
                    ),
                ]
            )
            return out

        def elapsed(a, b):
            return round(a.elapsed_time(b) * 1e6)

        save = predictor.remember
        with ExitStack() as stack:
            for src, attr, i in (
                (predictor, name, 0),
                (block, "verify", 2),
                (block, "commit", 4),
            ):
                stack.enter_context(
                    patch.object(src, attr, measure_call(getattr(src, attr), i, i + 1))
                )
            stack.enter_context(patch.object(predictor, "remember", remember))
            timed = small.timed(runner, q)
        torch.cuda.synchronize()
        ev.check(len(steps) == len(runner.checked), "Missed event")
        for i, step in enumerate(steps):
            row = self.outer[i]
            step[:0] = [elapsed(row[k], row[k + 1]) for k in range(6)]
        return {"timed": timed, "rows": steps}


def sample(runner, q, work):
    # A second, shorter run for operator attribution. Do not use these
    # times to estimate delivered tokens per second.
    n = audit.SAMPLE
    ids, _ = runner.generate(q, n, fixed=True)
    events = small.schedule(runner)
    probe = kernel_time.Window(False)
    actual, _ = probe.call(runner, q, n)
    study.equal(actual, ids, "Changed profiled output")
    study.equal(small.schedule(runner), events, "Changed profiled schedule")
    return {"output": accuracy.digest(ids), "events": events, **probe.aggregate(work)}


def benchmark(a, d, modules, model, tok, prompts, arm, ctrl, serial, marked):
    api, rust, att, rms = modules
    config = check.policy(arm)
    if arm == "A":
        options = {**config, "projection_bits": tuple(config["projection_bits"])}
        draft = api.load_mtp(a.root, binary=rust, **options)
    else:
        draft = api.load_dflux(
            a.root,
            a.draft,
            rust=rust,
            block_bits=config["block_bits"],
            fused=config["fused"],
        )
    packed = getattr(draft.network, "blocks", ())
    item = {
        "arm": arm,
        "policy": config,
        "draft_bytes": draft.nbytes,
        "blocks": [layer.bits for block in packed for layer in block.values()],
    }
    print("loaded", arm, item["draft_bytes"], flush=True)
    with ExitStack() as resources:
        bounds = Boundaries(api, model) if marked else None
        with api.front.observe(graph_only=True) as hits, ExitStack() as observer:
            if bounds is not None:
                bounds.install(observer)
            runner = resources.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=d["capacity"],
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **d["settings"],
                )
            )
        item["captures"] = hits.count("residual_path7")
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Changed short target")
        item["trace"] = ev.fingerprint(trace)
        item["proof"] = {
            name: small.verify(tok, runner, q, arm, serial["blocks"][name]["target"])
            for name, q in prompts.items()
        }
        runner.generate(prompts["code"], 32, fixed=True)
        item["marked"] = marked
        if marked:
            item["records"] = {
                name: bounds.measure(runner, q, arm) for name, q in prompts.items()
            }
            item["timed"] = {name: x["timed"] for name, x in item["records"].items()}
        else:
            item["timed"] = {
                name: small.timed(runner, q) for name, q in prompts.items()
            }
            if d["profile"] == "channel4":
                item["code64"] = sample(runner, prompts["code"], a.folder)
    print(
        "verified",
        arm,
        check.check_run(item, ctrl, serial),
        [x["total_ns"] for x in item["timed"].values()],
        flush=True,
    )
    return item


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    profile = a.profile
    dst = a.folder / (profile + ".json")
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh destination")
    r.setup()
    _, ctrl, sha, serial = check.controls(a.inputs, profile, True)
    original = ev.read(a.inputs / "dflux" / (profile + ".json"))
    check.verify(original, a.inputs, profile, True)
    d = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    d.update(
        profile=profile,
        capacity=2048,
        control=ev.fingerprint(ctrl),
        serial=serial["verified"],
        cache=sha,
        settings=check.previous.settings(profile),
        options=check.previous.options(profile),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        order=audit.ORDER,
        original=original["verified"],
        runs=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = previous.inputs(tok, a.prompts)
    d["prompts"] = {name: accuracy.digest(q[0].tolist()) for name, q in prompts.items()}
    modules = dash_run.modules()
    api = modules[0]
    torch.cuda.reset_peak_memory_stats()
    path = None
    if profile == "lossless-plus":
        model = api.load_lossless(a.root, **d["options"])
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (profile + ".safetensors")
        study.equal(study.file_hash(path), sha, "Changed private checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    print("loaded", profile, flush=True)
    for step, arm in enumerate(audit.ORDER):
        d["runs"].append(
            benchmark(a, d, modules, model, tok, prompts, arm, ctrl, serial, step >= 2)
        )
        gc.collect()
        torch.cuda.empty_cache()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["after"] = study.file_hash(path) if path else None
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = audit.verify(d, a.inputs, profile, True)
    tmp.rename(dst)
    print("completed", profile, result["per_block_ms"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
