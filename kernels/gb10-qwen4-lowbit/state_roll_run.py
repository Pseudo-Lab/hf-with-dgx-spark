"""Hold routing and signed attention fixed while changing recurrent writes."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import many_run
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import state_roll_check as check
import study
import tile_roll_run as roll


def make(api, att, runner, policy, key):
    ctx = nullcontext({})
    if key != check.sweep.BASE:
        period, warps = check.sweep.PARAMS[key]
        ctx = att.rust_batch_state(period=period, warps=warps)
    start = r.clock()
    with ctx as launches:
        worker, calls, expert, attention = roll.make(api, runner, policy, True)
    row = {
        "policy": key,
        "calls": calls,
        "expert_grid": expert,
        "attention_grid": attention,
        "delta_grid": dict(launches),
        "extra_bytes": worker.pending_state_bytes,
        "setup_ns": r.clock() - start,
    }
    check.config(row, policy, key)
    return worker, row


def clean(worker):
    p = worker._state_plan
    if p is not None:
        ev.check(
            p.depth == 0 and p.mode == p.limit == p.command.item(), "Uncommitted state"
        )


def short(worker, ids, gold, tail):
    result, steps = replay.proof(worker, ids, check.KMMLU)
    clean(worker)
    data = {"proof": result, "schedule": steps, "moves": list(worker.transitions)}
    check.short(data, gold, tail)
    return data


def timed(worker, xs):
    # Include a scheduled partial commit on the last slot of a wave even
    # when generate_queue returns before a final queued GPU copy finishes.
    h = replay.timed(worker, xs, check.roll.wide.LIMIT, sync=True)
    clean(worker)
    return h


def exercise(api, runner, att, model, short_work, waves, source, d):
    ab = check.ab
    (refs, wide, _, policy), _, selected = source
    gold = [dash.proof(model, runner, q, check.KMMLU, False) for q in short_work]
    d["short"] = gold
    d["lengths"] = [q.input_ids.size(1) for q in short_work]
    check.labels(gold, d["lengths"], refs[2]["results"])
    expected = wide["runs"][0]["serial"]
    short_ids = [q.input_ids for q in short_work]
    workers = {}
    for tag, key in ((ab.BASE, check.sweep.BASE), (ab.TUNED, selected)):
        worker, row = make(api, att, runner, policy, key)
        workers[tag] = worker
        d["arms"][tag] = row
        print("captured", tag, row["delta_grid"], row["extra_bytes"], flush=True)
        row["short"] = short(worker, short_ids, gold, False)
        print("short", tag, flush=True)
        with api.front.observe() as names:
            results, schedule = replay.proof(worker, waves, d["limit"])
        clean(worker)
        row["long"] = {
            "results": results,
            "schedule": schedule,
            "heads": names.count("shared_prompt_head"),
            "plans": names.count("prompt_plan"),
        }
        ab.proof(expected, row["long"], 32)
        print("long", tag, len(results), flush=True)

    for tag in ab.ORDER:
        run = timed(workers[tag], waves)
        ab.timing(expected, d["arms"][tag]["long"], run, 32)
        d["runs"].append({"layout": tag, "waves": [run]})
        print(tag, "measured", run["ns"], flush=True)

    # Compact graphs will write normally after switching away from the full
    # graph. Make the change only after both long-trial timings are complete.
    for tag, worker in workers.items():
        worker.enable_compact_tail()
        d["arms"][tag]["tail"] = short(worker, short_ids, gold, True)
        print("checked tail", tag, len(worker.transitions), flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    temp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not temp.exists(), "Choose a new directory")
    source = check.inputs(a)
    (refs, wide, samples, policy), table, _ = source
    path = a.private / (check.roll.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong packed weights")
    tok, short_work = many_run.inputs(a.root, refs[2], range(check.N))
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, wide["inputs"], "Different prompts")
    waves = [q.input_ids for q in work[: check.N]]
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    settings = check.ab.local.settings(check.roll.wide.PROFILE)
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        status=[
            wide["verified"],
            samples["verified"],
            table["verified"],
            refs[2]["verified"],
        ],
        settings=settings,
        cache=refs[3],
        profile=policy,
        width=32,
        panels=queue.PANELS,
        group=queue.GROUP,
        limit=check.roll.wide.LIMIT,
        arms={},
        runs=[],
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Wrong greedy decoder"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Serial replay changed")
        d["traces"] = ev.fingerprint(stamp)
        exercise(api, runner, att, model, short_work, waves, source, d)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(temp, d)
    print(check.audit(d, source, True), flush=True)
    temp.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for arg in ("root", "private", "suite", "folder"):
        p.add_argument(arg, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
