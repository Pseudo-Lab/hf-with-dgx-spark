"""Capture independent W3 graphs and alternate them on the same full-model inputs."""

import argparse
import gc
from pathlib import Path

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
import w3_routes_check as check


def captured(names, width):
    return [
        n
        for n in names
        if n.startswith("w3_")
        or (
            width == 32 and ("panel_i8_" in n or n.startswith(("mixer_", "w2_", "p4_")))
        )
    ]


def exercise(api, runner, width, prompts, gold):
    panels = {} if width == 8 else {"skip_idle": True, **queue.PANELS}
    limit = check.local.LIMIT if width == 8 else check.wide.LIMIT
    arms, workers = {}, {}
    for name in (check.BASE, check.TUNED):
        start = r.clock()
        with (
            api.front.w3_routes(name == check.TUNED),
            api.front.observe(graph_only=True) as names,
        ):
            worker = runner.batch(width, **panels).set_prefill_group(queue.GROUP)
        setup = r.clock() - start
        calls = captured(names, width)
        print("capture", width, name, len(calls), calls[:8], flush=True)
        study.equal(calls, check.layout(width, name), "Unexpected capture")
        workers[name] = worker
        arms[name] = {"calls": calls, "setup_ns": setup, "proofs": []}
    # Replay both outside the selection context. The graphs must remember
    # their own launch policy; neither gets a separate prefill or sampler.
    for name, worker in workers.items():
        for wave, row in zip(prompts, gold, strict=True):
            with api.front.observe() as obs:
                result, schedule = replay.proof(worker, wave, limit)
            got = {
                "results": result,
                "schedule": schedule,
                "heads": obs.count("shared_prompt_head"),
                "plans": obs.count("prompt_plan"),
            }
            check.proof(row, got, width)
            arms[name]["proofs"].append(got)
            print(
                "proof",
                width,
                name,
                len(row),
                sum(k["tokens"] for k in row),
                flush=True,
            )
    runs = []
    for name in check.ORDER:
        waves = []
        for wave, row, got in zip(prompts, gold, arms[name]["proofs"], strict=True):
            run = replay.timed(workers[name], wave, limit)
            check.timing(row, got, run, width)
            waves.append(run)
        runs.append({"layout": name, "waves": waves})
        print("timed", width, name, sum(z["ns"] for z in waves), flush=True)
    return {
        "width": width,
        "options": panels,
        "group": queue.GROUP,
        "limit": limit,
        "arms": arms,
        "runs": runs,
    }


@torch.inference_mode()
def run(a):
    r.setup()
    name = check.wide.PROFILE
    settings = check.local.settings(name)
    a.folder.mkdir(parents=True, exist_ok=True)
    dest = a.folder / "comparison.json"
    ev.check(not dest.exists(), "Choose a fresh directory")
    if a.probe:
        refs = queue.references(a, name)
    else:
        refs, short, long = check.inputs(a)
    path = a.private / (name + ".safetensors")
    study.equal(study.file_hash(path), refs[3], "Different weights")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    meta, s = check.local.encode(tok, a.repo)
    check.local.manifest(meta)
    w, info = replay.render(tok, a.suite, cuda=True)
    check.wide.inputs(info)
    small = [
        [t.to("cuda").input_ids for t in s[i]]
        for n, _, i in check.local.waves()
        if n == 8
    ]
    large = [[t.input_ids for t in w[i : i + 64]] for i in (0, 64)]
    if not a.probe:
        study.equal(meta, short["inputs"], "Different code prompts")
        study.equal(info, long["inputs"], "Different FIFO prompts")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        settings=settings,
        checkpoint=refs[3],
        groups=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None,
            "Need full vocabulary with no draft",
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Different decoder")
        d["traces"] = ev.fingerprint(stamp)
        if a.probe:
            for width, wave in ((8, small[0]), (32, large[0])):
                args = {} if width == 8 else {"skip_idle": True, **queue.PANELS}
                original = None
                for which in (check.BASE, check.TUNED):
                    with (
                        api.front.w3_routes(which == check.TUNED),
                        api.front.observe(graph_only=True) as names,
                    ):
                        worker = runner.batch(width, **args).set_prefill_group(
                            queue.GROUP
                        )
                    calls = captured(names, width)
                    print("capture", width, which, len(calls), calls[:8], flush=True)
                    study.equal(calls, check.layout(width, which), "Capture")
                    new = replay.proof(worker, wave, 8)
                    if original is not None:
                        study.equal(new, original, "Probe")
                    original = new
                    del worker
                print("probe", width, flush=True)
            return
        d["sources_verified"] = [short["verified"], long["verified"]]
        for width, prompts in zip(check.WIDTHS, (small, large), strict=True):
            d["groups"].append(
                exercise(
                    api, runner, width, prompts, check.expected(short, long, width)
                )
            )
            gc.collect()
            torch.cuda.empty_cache()
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    pending = dest.with_suffix(".pending")
    r.save(pending, d)
    print("verified", check.verify(d, (refs, short, long), True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "repo", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--probe", action="store_true")
    p.set_defaults(git=True)
    run(p.parse_args())
