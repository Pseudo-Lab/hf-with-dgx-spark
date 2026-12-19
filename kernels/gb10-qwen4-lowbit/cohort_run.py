"""Matched ABBA HTTP bursts after separate bitwise verification on Qwen4."""

import argparse
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import cohort_check as check
import evidence as ev
import raw_http_run as raw
import record as r
import retrieval_check
import search_check
import study

base = check.base


def encode(worker):
    return ["".join(str(i) for i in row) for row in worker.commits]


def trial(a, d, work, anchor, cell, model, packages, tok, mode, arm):
    api, binary, att, rms = packages
    width = cell[0]
    active = mode != "greedy"
    cfg = d["config"]
    shared = a.early or a.bf16_tiles or a.buffered
    depth = cfg["deep" if mode == "deep" or shared else "depth"]
    proposal = (
        api.load_mtp(
            a.root,
            depth=depth,
            adaptive=depth == 7,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
        )
        if active
        else None
    )
    with (
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            draft=proposal,
            retain_prefill=True,
            **cfg["settings"],
        ) as runner,
        runner.staged_prefill() if a.early and a.profile == base.W3 else nullcontext(),
    ):
        ev.check(
            ev.fingerprint(r.runner_stamp(runner, tok)) == d["traces"],
            "Unexpected single-request target traces",
        )
        with api.front.observe(graph_only=True) as hits:
            worker = (
                runner.concurrent_mtp(
                    width,
                    shared_qo=shared,
                    shared_routes=shared,
                    bf16_tiles=(a.bf16_tiles and mode == "tiles32")
                    or (a.buffered and a.profile == base.DENSE),
                    window_limit=cfg["limit"]
                    if a.buffered and mode == "pending"
                    else 0,
                    prefill_interval=check.INTERVAL[mode] if a.early else 0,
                )
                if active
                else runner.batch(width).set_prefill_group(cfg["group"])
            )
        graph = {
            "windows": worker.windows if active else {},
            "calls": dict(Counter(hits)),
            "resident": runner.prefill_bytes,
        }
        if a.buffered:
            graph["limit"] = worker.window_limit
        if a.early:
            graph["prefix_windows"] = worker._prefix.windows if worker._prefix else {}
        print("capture", mode, arm, graph, flush=True)
        check.capture(
            graph,
            a.profile,
            width,
            "deep" if shared else mode,
            pending=a.buffered and mode == "pending",
        )
        if a.bf16_tiles:
            check.vector_calls(graph["calls"], mode)
        checked = {} if arm == "a" else None
        if arm == "a":
            for name in base.names(cell):
                proof = raw.capture(model, runner, worker, work[name])
                study.equal(
                    proof,
                    anchor["proof"][name],
                    "Different IDs, logits or state " + name,
                )
                study.equal(
                    proof,
                    d["proof"].setdefault(name, proof),
                    "Different speculative proof",
                )
                if shared:
                    checked[name] = {
                        "prefix_steps": worker.prefix_steps,
                        "commits": encode(worker),
                    }
                print("proof", mode, name, sum(x["tokens"] for x in proof), flush=True)
        burst = {"mode": mode, "round": arm, "graph": graph, "runs": []}
        if shared:
            burst["checked"] = checked
        for name in base.names(cell):
            texts = [text for text, _ in work[name]]
            result = raw.request(tok, runner, worker, texts)
            summary = base.burst(result, anchor["inputs"][name], d["proof"][name])
            result.update(
                name=name,
                proof=ev.fingerprint(d["proof"][name]),
                commits=encode(worker) if active else None,
            )
            if shared:
                result["prefix_steps"] = worker.prefix_steps
            if a.early:
                check.schedule(result, d["proof"][name], mode)
            elif active:
                check.steps(
                    result["commits"],
                    d["proof"][name],
                    width,
                    deep=mode == "deep" or a.bf16_tiles or a.buffered,
                )
            burst["runs"].append(result)
            print(
                "http",
                mode,
                arm,
                name,
                round(summary["aggregate_tps"], 3),
                round(summary["ttft_ms"], 2),
                flush=True,
            )
            time.sleep(0.2)
        d["passes"].append(burst)


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    profile, width = a.profile, a.width
    cell = next(c for c in base.members("many") if c[0] == width)
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / check.filename(profile, width)
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Choose a new output")
    release, anchor = check.anchors(a, profile)
    work, meta = raw.inputs.materialize(
        a.root / "tokenizer-compat/tokenizer.json", a.prompts, release
    )
    study.equal(meta, anchor["inputs"], "Unexpected source prompts")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    for name in base.names(cell):
        for text, ids in work[name]:
            ev.check(
                raw.inputs.encode(tok.backend_tokenizer, text) == ids,
                "Runtime tokenizer mismatch",
            )
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCE)])
    d.update(
        profile=profile,
        width=width,
        limit=base.LIMIT,
        anchor=anchor["verified"],
        cache=anchor["cache"],
        traces=anchor["traces"],
        config=check.setup(profile, width, a.deep, a.early, a.bf16_tiles, a.buffered),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        proof={},
        passes=[],
    )
    torch.cuda.reset_peak_memory_stats()
    packages = raw.bench.modules()
    api = packages[0]
    if profile == base.DENSE:
        model = raw.context_run.staged_model(api, a.root)
        api.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
    else:
        path = a.private / (profile + ".safetensors")
        ev.check(study.file_hash(path) == d["cache"], "Wrong W3 weights")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=True)
    for mode, arm in check.experiment(a.deep, a.early, a.bf16_tiles, a.buffered):
        trial(a, d, work, anchor, cell, model, packages, tok, mode, arm)
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(
        ev.read(pending),
        a,
        profile,
        cell,
        release,
        anchor,
        deep=a.deep,
        early=a.early,
        tiles=a.bf16_tiles,
        buffered=a.buffered,
    )
    if a.early or a.bf16_tiles or a.buffered:
        methods = check.methods(a.bf16_tiles, a.buffered)
        print({tag: result[tag]["median"] for tag in methods}, flush=True)
    else:
        print(result["ratios"], result["steps"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "prompts", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("width", type=int, choices=check.DEPTH)
    check.options(p, depth=True)
    run(p.parse_args())
