"""Change just the 80 CUDA Rust expert launches in a 32-request graph."""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import study
import tile_roll_check as check
import w3_routes_run as original


def make(api, runner, policy):
    launch = api.front._launch
    dev = torch.device("cuda", torch.cuda.current_device())
    functions = import_module(api.__name__ + ".parity")._functions(dev)
    keys = {
        id(v): k for k, v in functions.items() if k.startswith("w3_") and "_tiles_" in k
    }
    actual = []

    def log(fn, blocks, threads, *tensors, rows=1, control=None):
        if id(fn) in keys and torch.cuda.is_current_stream_capturing():
            actual.append([keys[id(fn)], blocks, rows, threads])
        return launch(fn, blocks, threads, *tensors, rows=rows, control=control)

    cfg = [check.config(policy[k]) for k in check.SIDES]
    with (
        patch.object(api.front, "_launch", log),
        api.front.w3_tile_shapes(*cfg),
        api.front.observe(graph_only=True) as names,
    ):
        worker = runner.batch(32, skip_idle=True, **queue.PANELS).set_prefill_group(
            queue.GROUP
        )
    calls = original.captured(names, 32)
    study.equal(calls, check.layout(policy), "Different graph")
    study.equal(actual, check.launches(policy), "Unexpected grid")
    return worker, calls, actual


def exercise(api, runner, d, waves, gold):
    ab = check.ab
    workers = {}
    for tag in (ab.BASE, ab.TUNED):
        start = r.clock()
        worker, names, grid = make(api, runner, d["profiles"][tag])
        setup = r.clock() - start
        workers[tag] = worker
        arm = {"setup_ns": setup, "calls": names, "expert_grid": grid, "proofs": []}
        d["arms"][tag] = arm
        print("capture", tag, grid[:2], flush=True)
    for tag, worker in workers.items():
        for prompts, row in zip(waves, gold, strict=True):
            with api.front.observe() as calls:
                traces, schedule = replay.proof(worker, prompts, d["limit"])
            proof = {
                "results": traces,
                "schedule": schedule,
                "heads": calls.count("shared_prompt_head"),
                "plans": calls.count("prompt_plan"),
            }
            ab.proof(row, proof, 32)
            d["arms"][tag]["proofs"].append(proof)
            print("proof", tag, len(row), sum(x["tokens"] for x in row), flush=True)
    for tag in ab.ORDER:
        spans = []
        for wave, row, proof in zip(waves, gold, d["arms"][tag]["proofs"], strict=True):
            run = replay.timed(workers[tag], wave, d["limit"])
            ab.timing(row, proof, run, 32)
            spans.append(run)
        d["runs"].append({"layout": tag, "waves": spans})
        print("timed", tag, sum(v["ns"] for v in spans), flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = check.inputs(a)
    refs, long, samples, selected = source
    path = a.private / (check.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, long["inputs"], "Different inputs")
    waves = [[x.input_ids for x in work[i : i + 64]] for i in (0, 64)]
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    settings = check.ab.local.settings(check.wide.PROFILE)
    d.update(
        profiles={check.ab.BASE: check.profile.DEFAULT, check.ab.TUNED: selected},
        settings=settings,
        width=32,
        group=queue.GROUP,
        panels=queue.PANELS,
        limit=512,
        status=[long["verified"], samples["verified"]],
        cache=refs[3],
        arms={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Unexpected sampling path"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Serial replay changed")
        d["traces"] = ev.fingerprint(stamp)
        exercise(api, runner, d, waves, check.ab.expected(None, long, 32))
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(d, source, True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
