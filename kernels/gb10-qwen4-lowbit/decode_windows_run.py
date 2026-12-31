"""Profile CUDA graph nodes at early, middle and late decode on the same 32 prompts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import dash_run as dash
import decode_windows_check as check
import evidence as ev
import gpuwerk32_run as replay
import kernel_time as timing
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import state_vector_run as ab
import study
import vocab32_check as wide32
import vocab32_run as model_run


def trace(worker, prompts, folder):
    # The period starts after the first full state commit. CUDA profiler
    # setup and JSON export introduce delay. This is not a throughput run.
    plan = worker._state_plan
    replay_once = plan.replay
    i = 0
    windows = []
    active = None

    def observe(graph):
        nonlocal i, active
        if i - check.COUNT in check.STARTS:
            active.finish()
            windows.append(
                dict(active.aggregate(folder), start=i - check.COUNT, count=check.COUNT)
            )
            active = None
        if i in check.STARTS:
            torch.cuda.synchronize()
            active = timing.Window(False)
            active.p.start()
            active.running = True
        replay_once(graph)
        i += 1

    try:
        with patch.object(plan, "replay", observe):
            run = replay.timed(worker, prompts, wide32.LIMIT, sync=True)
    finally:
        if active is not None:
            active.finish()
    model_run.clean(worker)
    ev.check(i == 511 and len(windows) == 3, "Lost decode window")
    return windows, run


def exercise(api, runner, d, prompts, gold, folder):
    for tag in check.ORDER:
        vector = tag == "both"
        worker, row = model_run.capture(
            api,
            runner,
            wide32.settings("p8-wide"),
            vector=vector,
            tiles=vector,
            record_routes=True,
        )
        d["arms"][tag] = row
        ab.verify(api, runner, d, prompts, gold, tag, worker)
        row["windows"], row["instrumented"] = trace(worker, prompts, folder)
        wide32.timing(gold, row["instrumented"])
        print(tag, [z["calls"] for z in row["windows"]], flush=True)
        del worker


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = check.ab.inputs(a)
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
        exercise(
            api,
            runner,
            d,
            prompts,
            long["runs"][0]["serial"][: wide32.N],
            a.folder,
        )
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(list(check.audit(d, source, True)), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.ab.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)

    p.set_defaults(git=True)
    run(p.parse_args())
