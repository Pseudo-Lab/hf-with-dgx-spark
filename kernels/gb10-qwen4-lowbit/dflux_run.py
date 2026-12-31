"""Compare two proposal families with a fixed Qwen4 verifier on GB10."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as check
import draft_tiers_run as previous
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def correction(api):
    mod = import_module(api.__name__ + ".dflux")
    rng = torch.Generator(device="cuda").manual_seed(904)

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    base, ids = random(7, 128).sort(descending=True)
    delta = random(7, 16, 16)
    evidence = {
        "base": accuracy.checksum(base),
        "ids": accuracy.checksum(ids),
        "delta": accuracy.checksum(delta),
    }
    graphs = {}
    results = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for arm, fn in (("B", mod.reference), ("C", mod._path)):
            for _ in range(8):
                fn(base, ids, delta)
            graph = torch.cuda.CUDAGraph()
            saved = api.checks._CAPTURING.set(True)
            try:
                with torch.cuda.graph(graph, stream=stream):
                    results[arm] = fn(base, ids, delta)
            finally:
                api.checks._CAPTURING.reset(saved)
            graphs[arm] = graph
            for _ in range(check.REPLAYS):
                graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    for field, want, got in zip(
        ("tokens", "scores"), results["B"], results["C"], strict=True
    ):
        ev.check(
            torch.equal(accuracy.bits(got), accuracy.bits(want)),
            "Different scores or tokens",
        )
        evidence[field] = accuracy.checksum(want)
    evidence.update(replays=check.REPLAYS, measurements=[])
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for arm in check.MICRO:
        graph = graphs[arm]
        start.record()
        for _ in range(check.REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        evidence["measurements"].append(
            {"arm": arm, "ns": round(start.elapsed_time(end) * 1e6)}
        )
    check.micro(evidence)
    return evidence


def schedule(runner):
    return [list(row) for row in zip(runner.checked, runner.accepted, strict=True)]


def verify(tok, runner, prompt, arm, expected):
    full = []
    predict = runner.predictor.predict

    def copy(n):
        ids, confidence = predict(n)
        full.append((ids.clone(), confidence.clone()))
        return ids, confidence

    with (
        patch.object(runner.predictor, "predict", copy) if arm != "A" else nullcontext()
    ):
        got = check.stamp(previous.proof(tok, runner, prompt, set()))
    study.equal(got, check.stamp(expected), "Different serial target")
    decisions = schedule(runner)
    check.schedule(decisions, arm)
    candidate = None
    if arm != "A":
        all_ids = torch.stack([item[0].view(7) for item in full])
        scores = torch.stack([item[1].view(7) for item in full])
        ev.check(
            all_ids.shape == scores.shape == (len(decisions), 7)
            and torch.isfinite(scores).all().item()
            and ((scores >= 0) & (scores <= 1)).all().item(),
            "Incomplete or invalid DFlux decisions",
        )
        candidate = {
            "shape": list(all_ids.shape),
            "ids": accuracy.checksum(all_ids),
            "confidence": accuracy.checksum(scores),
        }
    return {"target": ev.fingerprint(got), "candidate": candidate, "events": decisions}


def timed(runner, q):
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(q, check.N, fixed=True, streamer=timer)
    end = r.clock()
    ev.check(len(timer.times) == check.N + 1 and len(ids) == check.N, "Missing output")
    return {
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "output": accuracy.digest(ids),
        "events": ev.fingerprint(schedule(runner)),
        "cache": ev.fingerprint(previous.state(runner, q)),
    }


def benchmark(a, d, modules, model, tok, prompts, arm, ctrl, serial):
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
        with api.front.observe(graph_only=True) as hits:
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
            name: verify(tok, runner, q, arm, serial["blocks"][name]["target"])
            for name, q in prompts.items()
        }
        runner.generate(prompts["code"], 32, fixed=True)
        item["timed"] = {name: timed(runner, q) for name, q in prompts.items()}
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
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=profile,
        capacity=2048,
        control=ev.fingerprint(ctrl),
        serial=serial["verified"],
        cache=sha,
        settings=check.previous.settings(profile),
        options=check.previous.options(profile),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        order=check.ORDER,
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
    d["micro"] = correction(api)
    print("correction", check.micro(d["micro"]), flush=True)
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
    for arm in check.ORDER:
        d["runs"].append(
            benchmark(a, d, modules, model, tok, prompts, arm, ctrl, serial)
        )
        gc.collect()
        torch.cuda.empty_cache()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["after"] = study.file_hash(path) if path else None
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.verify(d, a.inputs, profile, True)
    tmp.rename(dst)
    print("completed", profile, result["timings"]["both"]["changes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
