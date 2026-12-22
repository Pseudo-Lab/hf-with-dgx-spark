"""Confirm the eight-row state schedule on unchanged code prompts and weights."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import evidence as ev
import gpuwerk32_run as replay
import logit_stream as stream
import record as r
import retrieval_check
import search_check
import spark_local_run as local
import state_code_check as check
import study


def clean(worker, key):
    p = worker._state_plan
    if key == check.state.BASE:
        ev.check(p is None, "Expected the ordinary Triton path")
        return
    ev.check(
        p.period == p.limit == 4
        and p.warps == 16
        and p.depth == 0
        and p.mode == 4
        and p.command.item() == 4,
        "Dirty state on release",
    )


def compare(runner, d, prompts, gold, *, protocol=check, capture=None):
    att = runner.attention
    workers = {}
    for key in protocol.ORDER[:2]:
        ctx = (
            nullcontext({})
            if key == check.state.BASE
            else att.rust_batch_state(period=4, warps=16)
        )
        start = r.clock()
        with ctx as launches:
            if capture is None:
                worker = runner.batch(check.SIZE).set_prefill_group(check.SIZE)
                extra = {}
            else:
                worker, extra = capture(runner, key)
        arm = {
            "policy": key,
            "setup_ns": r.clock() - start,
            "delta_grid": dict(launches),
            "extra_bytes": worker.pending_state_bytes,
            "proofs": [],
            **extra,
        }
        protocol.setup(arm, key)
        clean(worker, key)
        print("captured", key, arm["delta_grid"], arm["extra_bytes"])
        workers[key] = worker
        d["arms"][key] = arm
    for key, worker in workers.items():
        for xs, expected in zip(prompts, gold, strict=True):
            rows, slots = stream.proof(worker, xs, check.code.LIMIT)
            clean(worker, key)
            test = {"results": rows, "schedule": slots}
            check.proof(test, expected)
            d["arms"][key]["proofs"].append(test)
            print("matched", key, sum(row["tokens"] for row in rows))
    for key in protocol.ORDER:
        worker = workers[key]
        times = []
        for xs, expected in zip(prompts, gold, strict=True):
            value = replay.timed(worker, xs, check.code.LIMIT, sync=True)
            check.code.times(value, expected)
            clean(worker, key)
            times.append(value)
        d["runs"].append({"policy": key, "waves": times})
        print("timed", key, sum(t["ns"] for t in times))


@torch.inference_mode()
def run(a, *, protocol=check, capture=None):
    r.setup()
    name = a.profile
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / (name + ".json")
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Would overwrite an earlier result")
    inputs = protocol.sources(a, name)
    refs, prior, selected = inputs
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    meta, work = check.code.encode(tok, a.repo)
    study.equal(meta, prior["inputs"], "Different code workload")
    groups = [[x.to("cuda").input_ids for x in work[s]] for s in check.WAVES]
    gold = [prior["serial"][s] for s in check.WAVES]
    d = r.environment([retrieval_check.source(k) for k in sorted(protocol.SOURCES)])
    d.update(
        profile=name,
        prior=prior["verified"],
        sweep=selected,
        checkpoint=refs[3],
        settings=check.code.settings(name),
        greedy=True,
        draft=False,
        limit=check.code.LIMIT,
        width=check.SIZE,
        group=check.SIZE,
        arms={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    _model, decoder = local.prepare(a, refs)
    with decoder as runner:
        ev.check(
            runner.predictor is None and runner.head is None,
            "Use the whole target head and no draft",
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Changed verification traces")
        d["traces"] = ev.fingerprint(stamp)
        compare(runner, d, groups, gold, protocol=protocol, capture=capture)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    print("checked", name, protocol.audit(d, name, inputs, True))
    tmp.replace(dst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    check.options(cli)
    for name in ("root", "private", "repo", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("profile", choices=check.MODELS)
    cli.set_defaults(git=True)
    run(cli.parse_args())
