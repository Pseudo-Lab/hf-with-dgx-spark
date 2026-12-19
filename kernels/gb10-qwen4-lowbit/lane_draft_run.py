"""Full-vocabulary proof and separate ID-only clocks for the 3.5-bit table."""

import argparse
import gc
from pathlib import Path

import torch

import accuracy
import compact_mtp_run
import evidence as ev
import holdout
import lane_draft_check as check
import lane_model_run as build
import many_run
import nested_run
import record as r
import study


def timed(worker, x, expected, active):
    label = expected["result"]
    limit = holdout.LIMITS[label["task"]]
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = worker.generate(x, limit, streamer=timer)
    end = r.clock()
    ev.check(
        len(timer.times) == len(ids) + 1 and len(ids) == label["length"],
        "Wrong clock count",
    )
    n = x.shape[1] + len(ids) - 1
    ev.check(n == worker.length == int(worker.position.item()), "Changed position")
    state = r.cache_stamp(r.from_runner(worker, n), n)
    study.equal(state, expected["cache"], "Timed cache differs")
    events = ""
    if active:
        events = "".join(
            format(v, "x")
            for row in zip(
                worker.drafted,
                worker.checked,
                worker.accepted,
                worker.copied,
                strict=True,
            )
            for v in row
        )
    item = {
        "ids_sha256": accuracy.digest(x[0].tolist()),
        "output_sha256": accuracy.digest(ids),
        "eos": ids[-1] in accuracy.EOS,
        "output_tokens": len(ids),
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "cache": ev.fingerprint(state),
        "events": events,
    }
    check.check_timing([item], [expected], active)
    return item


def trial(a, i, model, nested, table, packages, tok, work, cases, baseline, expected):
    mode = check.ORDER[i]
    active = mode == "compact"
    cfg = check.config(active)
    api, binary, att, rms = packages
    ctx = (
        api.load_mtp(
            a.root,
            depth=cfg["depth"],
            adaptive=True,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
            **cfg["flags"],
        )
        if active
        else None
    )
    entry = {
        "mode": mode,
        "config": cfg,
        "layout": compact_mtp_run.projection(ctx, cfg["flags"]["ko_prefix"])
        if active
        else None,
        "full": None,
        "timed": [],
    }
    with (
        nested.activate(model, table, grouped=cfg["grouped"]),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=ctx,
            capacity=2048,
            retain_prefill=True,
            **cfg["settings"],
        ) as worker,
    ):
        if active:
            worker.enable_suffix(wide=True, series=cfg["series"])
        ev.check(worker.head is None, "Expected full target vocabulary")
        entry["bytes"] = sum(v.nbytes for v in model.state_dict().values())
        ev.check(
            entry["bytes"] == check.qa.lane.size("packed3"), "Unexpected model size"
        )
        traces = r.runner_stamp(worker, tok)
        study.equal(traces, baseline, "Changed fixed traces")
        entry["traces"] = ev.fingerprint(traces)
        print("start", i, mode, entry["bytes"], flush=True)
        if i < 2:
            verified = []
            start = r.clock()
            for j in range(0, len(work), 25):
                batch = slice(j, j + 25)
                answers = nested_run.proof(
                    worker, tok, work[batch], cases, check.INDICES[batch]
                )
                study.equal(
                    answers, expected[batch], "Different scores, tokens or state"
                )
                verified.extend(answers)
                print(
                    "checked",
                    mode,
                    len(verified),
                    round((r.clock() - start) / 1e9, 2),
                    flush=True,
                )
            entry["full"] = ev.fingerprint(verified)
        for x in r.inputs(tok).values():
            worker.generate(x.input_ids, 32, streamer=r.b.TokenTimer())
        for j, (x, row) in enumerate(zip(work, expected, strict=True), 1):
            entry["timed"].append(timed(worker, x.input_ids, row, active))
            if j % 25 == 0:
                print(
                    "timed",
                    mode,
                    j,
                    round(sum(t["total_ns"] for t in entry["timed"]) / 1e9, 2),
                    flush=True,
                )
    return entry


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    target = a.folder / "panel3.json"
    pending = target.with_suffix(".pending")
    ev.check(not target.exists() and not pending.exists(), "Choose a new output")
    refs, packages, nested, model, d = build.setup(a, check, check.BITS)
    controls = check.baseline(a.inputs, True, refs)
    _, anchor, panel, _ = controls
    d.update(anchor=anchor["verified"], panel_sha=panel["verified"], passes=[])
    tok, work = many_run.inputs(a.root, refs[1], check.INDICES)
    cases = list(holdout.questions(r.q))
    start = r.clock()
    table = build.prepare(
        a.root, nested.lane_tables, refs[4], check.BITS, d, compact_only=True
    )["packed3"]
    d["prepare_ns"] = r.clock() - start
    check.qa.lane.matrices(d, refs[-1], compact_only=True)
    check.sched.payload(d, anchor, check.BITS)
    for i in range(len(check.ORDER)):
        gc.collect()
        torch.cuda.empty_cache()
        entry = trial(
            a,
            i,
            model,
            nested,
            table,
            packages,
            tok,
            work,
            cases,
            anchor["passes"][1]["traces"],
            panel["passes"][0]["answers"],
        )
        d["passes"].append(entry)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(ev.read(pending), controls, True)["gain"], flush=True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
