"""Test the same loaded Qwen4 target across the sparse-context cutoff."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import ranked_inputs as text
import ranked_suffix_check as check
import record as r
import retrieval_check
import search_check
import study


def select(runner, mode):
    if mode == "reference":
        return
    wide = mode == "mixer"
    runner.enable_suffix(
        wide, wide=wide, series=wide, double=wide, quad=wide, octet=wide
    )


def layout(runner, calls):
    blocks = [runner.blocks[w] for w in check.WIDE]
    ev.check(runner._rust_screen, "Missing grouped W4 screen")
    return {
        "capacity": runner.capacity,
        "depth": runner.predictor.depth,
        "expert_tiles": [b.expert_tile for b in blocks],
        "attn_tiles": [b.attn_tile for b in blocks],
        "mixer": [b.rust_mixer for b in blocks],
        "retained": runner.prefill_bytes,
        "head": runner.head.index.nbytes,
        "gate_kv": len(runner.gate_kv._ops),
        "ranked_eights": calls.count((runner.capacity, 8)),
    }


def measure(root, records, folder, cap, mode):
    native = mode == "reference"
    target = folder / f"{cap}-{mode}.json"
    ev.check(not target.exists(), "Use a fresh results folder")
    r.setup()
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    ref = None if native else ev.read(folder / f"{cap}-reference.json")
    if ref:
        check.verify(ref, base, None, cap, git=True)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    meta = text.metadata(cap)
    prompts = {}
    for task, record in meta.items():
        x = r.q.encode(tok, text.prompt(cap, task))
        study.equal(
            accuracy.digest(x.input_ids[0].tolist()),
            record["ids"],
            "Changed tokenization",
        )
        prompts[task] = x
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        mode=mode,
        capacity=cap,
        reference=None if native else ref["verified"],
        prompts=meta,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        proof={},
        runs=[],
    )
    packages = None if native else dash.modules()
    model, ctx, _ = dash.prepare(root, data, native, capacity=cap, packages=packages)
    order = ("reference",) if native else check.PLAN
    with torch.inference_mode(), ExitStack() as stack:
        if native:
            runner = stack.enter_context(ctx)
            traces = r.native_stamp(model, tok)
        else:
            att = packages[2]
            with att.suffix.observe(split=True) as calls:
                runner = stack.enter_context(ctx)
            data["layout"] = layout(runner, calls)
            print("capture", data["layout"], flush=True)
            check.placement(data["layout"], cap)
            traces = r.runner_stamp(runner, tok)
        study.equal(traces, base["traces"], "Fixed short traces")
        data["traces"] = ev.fingerprint(traces)
        torch.cuda.reset_peak_memory_stats()
        for arm in dict.fromkeys(order):
            select(runner, arm)
            results = {}
            for task, inputs in prompts.items():
                resp = dash.proof(model, runner, inputs, text.MAXIMUM[task], native)
                if not native:
                    study.equal(
                        resp,
                        ref["proof"]["reference"][task],
                        "All FP32 logits, IDs and state for " + task,
                    )
                results[task] = resp
                print("proof", cap, arm, task, resp["tokens"], flush=True)
            data["proof"][arm] = results
        for arm in order:
            select(runner, arm)
            series = {}
            for task, inputs in prompts.items():
                result = dash.timed(
                    runner, inputs, text.MAXIMUM[task], arm, data["proof"][arm][task]
                )
                print(
                    cap,
                    arm,
                    task,
                    round(check.dash.rate(result), 2),
                    max([k for _, k, _, _ in result["events"]], default=0),
                    flush=True,
                )
                series[task] = result
            data["runs"].append({"method": arm, "samples": series})
        data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    check.verify(data, base, ref, cap, git=True)
    r.save(target, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("capacity", type=int, choices=text.LENGTH)
    p.add_argument("mode", choices=("reference", "mixer"))
    a = p.parse_args()
    measure(a.root, a.records, a.folder, a.capacity, a.mode)
