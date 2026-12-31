"""Measure the same public W3 queue entry point with and without selected kernels."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import generate
import gpuwerk32_run as replay
import packed_queue_check as queue
import queue32_check as check
import record as r
import retrieval_check
import search_check
import state_roll_run as state
import study
import tile_roll_run as tile


def capture(api, runner, profile):
    start = r.clock()
    policy, paired = check.kernels(profile)

    def factory():
        return generate.prepare_queue32(runner, profile["panels"], profile["state"])

    worker, names, grid, attention = tile.make(
        api, runner, policy, paired, factory=factory
    )
    plan = worker._state_plan
    delta = {} if plan is None else dict(plan.calls)
    key = None if plan is None else f"p{plan.period}w{plan.warps}"
    row = {
        "setup_ns": r.clock() - start,
        "calls": names,
        "expert_grid": grid,
        "attention_grid": attention,
        "delta_grid": delta,
        "extra_bytes": worker.pending_state_bytes,
        "state": key,
        "proofs": [],
    }
    check.arm(row, profile)
    return worker, row


def exercise(api, runner, d, waves, gold):
    ab = check.ab
    workers = {}
    for tag, profile in d["profiles"].items():
        workers[tag], d["arms"][tag] = capture(api, runner, profile)
        print("captured", tag, profile, flush=True)
    for tag, worker in workers.items():
        for prompts, row in zip(waves, gold, strict=True):
            with api.front.observe() as calls:
                traces, schedule = replay.proof(worker, prompts, d["limit"])
            state.clean(worker)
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
            run = state.timed(workers[tag], wave)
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
    refs, long, hashes, profiles = source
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
        profiles=profiles,
        settings=settings,
        width=32,
        group=queue.GROUP,
        panels=queue.PANELS,
        limit=512,
        status=hashes,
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
