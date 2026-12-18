"""Compare full and bounded W4 target heads, with both Qwen4 draft families."""

import argparse
import gc
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import affine_head_check as check
import dash_run
import dflux_check as duo
import dflux_run as small
import draft_tiers_run as prev
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def raw(runner, api, x):
    target = import_module(api.__name__ + ".target")
    return target._linear(runner.model.lm_head, x, runner.front)


def performance(runner, api, samples):
    """Feed real verifier activations to each graph in the same order."""
    groups = {}
    for x in samples:
        groups.setdefault(len(x), []).append(x)
    graphs = {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    for n, values in groups.items():
        source = values[0].clone()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            raw(runner, api, source)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        mark = api.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=side):
                result = raw(runner, api, source)
        finally:
            api.checks._CAPTURING.reset(mark)
        graphs[n] = graph, source, result
    report = []
    for x in samples:
        graph, src, ref = graphs[len(x)]
        src.copy_(x)
        graph.replay()
        got = runner.head.select(x)
        count = runner.head.graphs[len(x)][3]
        live = got.isfinite()
        ev.check(
            int(count) == live.sum().item()
            and torch.equal(accuracy.bits(ref[live]), accuracy.bits(got[live])),
            "A retained BF16 score changed",
        )
        for fixed in (False, True):
            study.equal(
                runner._pick(got, fixed, None).tolist(),
                runner._pick(ref, fixed, None).tolist(),
                "Different argmax or EOS policy",
            )
        report.append([len(x), int(count)])
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for key in check.MICRO:
        start.record()
        for x in samples:
            if key == "F":
                graph, src, _ = graphs[len(x)]
                src.copy_(x)
                graph.replay()
            else:
                runner.head.select(x)
        end.record()
        end.synchronize()
        times.append(round(start.elapsed_time(end) * 1e6))
    return {"rows": report, "sha": accuracy.checksum(torch.cat(samples)), "ns": times}


def projected(runner):
    return 0 if runner.head is None else runner.head.projected


def live(runner, q, *, logits=False):
    # Free EOS and fixed length are separate checks.
    start = projected(runner)
    ids, values = runner.generate(q, duo.N, fixed=False, output_logits=logits)
    n = q.size(1) + len(ids) - 1
    ev.check(
        runner.length == n and int(runner.position.item()) == n,
        "Changed termination position",
    )
    receipt = {
        "output": accuracy.digest(ids),
        "tokens": len(ids),
        "last": ids[-1],
        "cache": ev.fingerprint(r.cache_stamp(r.from_runner(runner, n), n)),
        "events": small.schedule(runner),
    }
    if logits:
        mat = torch.cat(values).view(len(ids), ev.V).float()
        ev.check(
            projected(runner) == start and mat.argmax(-1).tolist() == ids,
            "Invalid full-logit path",
        )
        receipt["logits"] = accuracy.checksum(mat)
    return receipt


def inspect(api, runner, tok, q, arm, target):
    start = projected(runner)
    proof = small.verify(tok, runner, q, arm, target)
    ev.check(projected(runner) == start, "Screen used in full logit verification")
    eos = live(runner, q, logits=True)
    study.equal(
        live(runner, q),
        {k: v for k, v in eos.items() if k != "logits"},
        "Changed free-EOS decision",
    )
    item = {"proof": proof, "free": eos}
    if runner.head is not None:
        select = runner.head.select
        samples = []

        def save(x):
            samples.append(x.clone())
            return select(x)

        with patch.object(runner.head, "select", save):
            timed = small.timed(runner, q)
        study.equal(
            timed["output"], target["output"], "Changed IDs on diagnostic request"
        )
        study.equal(small.schedule(runner), proof["events"], "Changed verification")
        item["micro"] = performance(runner, api, samples)
    return item


def trial(a, modules, model, ctrl, serial, tok, prompts, key, initial):
    api, rust, att, rms = modules
    arm, head = key
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    cfg = duo.policy(arm)
    if arm == "A":
        draft = api.load_mtp(
            a.root,
            binary=rust,
            **{**cfg, "projection_bits": tuple(cfg["projection_bits"])},
        )
    else:
        draft = api.load_dflux(a.root, a.draft, rust=rust, block_bits=4)
    data = {
        "key": key,
        "policy": cfg,
        "draft_bytes": draft.nbytes,
        "settings": check.settings(head, native=a.native),
        "initial": initial,
    }
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **data["settings"],
                )
            )
        torch.cuda.synchronize()
        data.update(
            setup_ns=perf_counter_ns() - start,
            allocated=torch.cuda.memory_allocated(),
            paths=hits.count("residual_path7"),
            seeds=hits.count("vocab4_seed"),
            reranks=hits.count("vocab4_score"),
            native=sum(hits.count(f"native_head{j}") for j in (2, 4, 8)),
            index_bytes=runner.head.index.nbytes if runner.head else 0,
        )
        print(
            "ready", key, data["seeds"], data["reranks"], data["allocated"], flush=True
        )
        if initial:
            traces = r.runner_stamp(runner, tok)
            study.equal(traces, ctrl["traces"], "Changed short controls")
            data["traces"] = ev.fingerprint(traces)
            data["checks"] = {}
            for name, q in prompts.items():
                data["checks"][name] = inspect(
                    api, runner, tok, q, arm, serial["blocks"][name]["target"]
                )
                print("proof", key, name, flush=True)
        runner.generate(prompts["code"], 32, fixed=True)
        data["timed"] = {}
        for name, q in prompts.items():
            before = projected(runner)
            t = small.timed(runner, q)
            t["projected"] = projected(runner) - before
            data["timed"][name] = t
        data["peak"] = torch.cuda.max_memory_allocated()
    print("timed", key, [x["total_ns"] for x in data["timed"].values()], flush=True)
    return data


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh folder")
    r.setup()
    _, ctrl, sha, serial, old = check.sources(a.inputs, True)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = prev.inputs(tok, a.prompts)
    d.update(
        profile="channel4",
        capacity=2048,
        cache=sha,
        serial=serial["verified"],
        baseline=old["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        prompts={name: accuracy.digest(q[0].tolist()) for name, q in prompts.items()},
        runs=[],
    )
    modules = dash_run.modules()
    api = modules[0]
    path = a.private / "channel4.safetensors"
    study.equal(study.file_hash(path), sha, "Changed private checkpoint")
    model = api.load_cache(a.root, path)
    d["model_bytes"] = sum(t.nbytes for t in model.state_dict().values())
    api.prepare_(model)
    ev.check(model.lm_head.packed.bits == 4, "Expected the Channel4 affine head")
    for i, key in enumerate(check.ORDER):
        gc.collect()
        torch.cuda.empty_cache()
        d["runs"].append(
            trial(a, modules, model, ctrl, serial, tok, prompts, key, i < 4)
        )
    d["after"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.verify(d, a.inputs, True, native=a.native)
    tmp.rename(dst)
    print("completed", result["timings"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--native", action="store_true")
    run(parser.parse_args())
