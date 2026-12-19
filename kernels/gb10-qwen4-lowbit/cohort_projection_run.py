"""Time three Qwen4 MTP projections with and without CUDA event instrumentation."""

import argparse
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import cohort_projection_check as check
import cohort_run as previous
import evidence as ev
import raw_http_run as raw
import record as r
import retrieval_check
import search_check
import study

base = check.base


def call(worker, name, prompts, reference, *, instrumented):
    events = (
        [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in reference
        ]
        if instrumented
        else []
    )
    first = None
    original = worker.proposer.replay
    idx = 0
    clock = time.perf_counter_ns

    def replay(take):
        nonlocal first, idx
        if not idx:
            first = clock()
        if instrumented:
            start, end = events[idx]
            start.record()
            original(take)
            end.record()
        else:
            original(take)
        idx += 1

    with patch.object(worker.proposer, "replay", replay):
        torch.cuda.synchronize()
        before = clock()
        out, saved = worker.generate_queue(prompts, base.LIMIT)
        torch.cuda.synchronize()
        after = clock()
    ev.check(
        idx == len(reference) and not any(saved),
        "Unexpected replay count or logit collection",
    )
    return {
        "name": name,
        "outputs": [accuracy.digest(seq) for seq in out],
        "commits": previous.encode(worker),
        "first": None if instrumented else first - before,
        "wall": None if instrumented else after - before,
        "events": [round(a.elapsed_time(b) * 1e6) for a, b in events]
        if instrumented
        else None,
    }


def trial(a, d, work, anchor, cell, model, packages, tok, mode, verify, history):
    api, binary, att, rms = packages
    width = cell[0]
    cfg = d["config"]
    proposal = api.load_mtp(
        a.root, depth=cfg["depth"], binary=binary, projection_bits=tuple(cfg["bits"])
    )
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=cfg["capacity"],
        draft=proposal,
        retain_prefill=True,
        **cfg["settings"],
    ) as runner:
        ev.check(
            ev.fingerprint(r.runner_stamp(runner, tok)) == d["traces"],
            "Unexpected single-request target traces",
        )

        with api.front.observe(graph_only=True) as hits:
            worker = runner.concurrent_mtp(width, **check.switches(mode))
        graph = {
            "windows": worker.windows,
            "calls": dict(Counter(hits)),
            "resident": runner.prefill_bytes,
        }
        check.http.capture(graph, a.profile, width, "mtp")
        state = {
            "mode": mode,
            "graph": graph,
            "switches": {
                "shared_qo": worker.shared_qo,
                "shared_routes": worker.shared_routes,
            },
            "proof": {},
            "calls": [],
        }
        names = base.names(cell)
        print("start", mode, verify, flush=True)
        gold = anchor["proof"]
        if verify:
            for name in names:
                proof = raw.capture(model, runner, worker, work[name])
                study.equal(proof, gold[name], "Different logits, IDs or final cache")
                study.equal(
                    previous.encode(worker),
                    history[name],
                    "Different per-slot acceptance",
                )
                state["proof"][name] = ev.fingerprint(proof)
        for i, name in enumerate([*names, names[1]]):
            profile = i == len(names)
            prompts = [raw.gpu(ids) for _, ids in work[name]]
            item = call(worker, name, prompts, history[name], instrumented=profile)
            timing = check.sample(item, gold[name], history[name], instrumented=profile)
            print(mode, name, timing, flush=True)
            if profile:
                state["probe"] = item
            else:
                state["calls"].append(item)
        d["passes"].append(state)


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    profile, width = a.profile, a.width
    cell = next(c for c in base.members("many") if c[0] == width)
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / check.http.filename(profile, width)
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Choose a new output")
    release, anchor, prev, commits = check.inputs(a, profile, cell)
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
        config=check.http.config(profile, width),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        http=prev,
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
    for i, mode in enumerate(check.ORDER):
        trial(a, d, work, anchor, cell, model, packages, tok, mode, i < 3, commits)
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(ev.read(pending), a, profile, cell, anchor, prev, commits)
    print({k: v["median"] for k, v in result.items()}, flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "prompts", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.http.PROFILES)
    p.add_argument("width", type=int, choices=check.http.DEPTH)
    check.options(p)
    run(p.parse_args())
