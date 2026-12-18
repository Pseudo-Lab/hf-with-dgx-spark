"""One physical transpose after eight updates, one restore at release."""

import argparse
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
import state_vector_check as check
import study
import vocab32_check as wide32
import vocab32_run as model_run


def verify(api, runner, d, prompts, gold, tag, worker):
    steps = {"commands": [], "release": [], "restores": 0}
    plan = worker._state_plan
    replay_once = plan.replay
    finish = plan.finish
    membership = runner.attention.membership
    launch = membership._launch

    def counted(graph):
        replay_once(graph)
        steps["commands"].append(plan.mode)

    def release():
        if plan.depth or plan.packed:
            steps["release"].append([plan.depth, plan.packed])
        finish()

    def watch(fn, *args, **kwargs):
        if plan.vector and fn is plan.restore:
            steps["restores"] += 1
        return launch(fn, *args, **kwargs)

    # Count only in proof mode. No Python callbacks in the timed loop.
    with (
        patch.object(plan, "replay", counted),
        patch.object(plan, "finish", release),
        patch.object(membership, "_launch", watch),
        api.front.observe() as calls,
    ):
        traces, schedule = replay.proof(worker, prompts, d["limit"])
    check.modes(tag, steps)
    d["arms"][tag]["steps"] = steps
    model_run.clean(worker)
    proof = {
        "results": traces,
        "schedule": schedule,
        "heads": calls.count("shared_prompt_head"),
        "plans": calls.count("prompt_plan"),
    }
    wide32.proof(gold, proof)
    d["arms"][tag]["proof"] = proof
    print("proof", tag, sum(x["tokens"] for x in gold), flush=True)


def exercise(api, runner, d, prompts, gold):
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = model_run.capture(
            api, runner, wide32.settings("p8-wide"), vector=tag == "vector"
        )
        d["arms"][tag] = row
        print("captured", tag, row["delta_grid"], flush=True)
    for tag, worker in workers.items():
        verify(api, runner, d, prompts, gold, tag, worker)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        model_run.clean(worker)
        wide32.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)

    del workers


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = check.inputs(a)
    refs, long = source
    path = a.private / (wide32.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, long["inputs"], "Different inputs")
    prompts = [x.input_ids for x in work[: wide32.N]]
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    settings = wide32.preset.ab.local.settings(wide32.wide.PROFILE)
    d.update(
        settings=settings,
        width=32,
        group=queue.GROUP,
        panels=queue.PANELS,
        limit=512,
        status=long["verified"],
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
        exercise(api, runner, d, prompts, long["runs"][0]["serial"][: wide32.N])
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
