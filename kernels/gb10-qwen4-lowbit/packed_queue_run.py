"""Shared prefill on packed experts, then a fixed-capacity FIFO with a shrinking tail."""

import argparse
import importlib
from contextlib import contextmanager
from pathlib import Path
from queue import SimpleQueue

import torch

import accuracy
import dash_run as dash
import evidence as ev
import holdout
import many_run
import packed_queue_check as check
import record as r
import refill_run as fifo
import retrieval_check
import search_check
import study


def wave(worker, work, indices, width, *, inspect=False):
    worker.set_prefill_group(width)
    runner = worker.runner
    prefill = importlib.import_module(type(worker).__module__).prefill_group
    ids = [work[i].input_ids for i in indices]
    slots = list(range(len(ids)))
    start = r.clock()
    scores = list(prefill.load(worker, slots, ids))
    choices = torch.cat([runner._pick(row, False, None).reshape(1) for row in scores])
    first = choices.tolist()
    elapsed = r.clock() - start
    if not inspect:
        return {"width": width, "first": accuracy.digest(first), "ns": elapsed}
    evidence = []
    for j, (x, y) in enumerate(zip(ids, scores, strict=True)):
        slot = worker.slots[j]
        n = x.size(1)
        ev.check(n == slot.length == int(slot.position.item()), "Wrong slot")
        z = y.view(1, ev.V).float()
        ev.check(
            torch.isfinite(z).all() and z.argmax().item() == first[j],
            "Invalid first score",
        )
        evidence.append(
            {
                "ids": accuracy.digest(x[0].tolist()),
                "length": n,
                "logits": accuracy.checksum(z),
                "cache": r.cache_stamp(r.from_runner(slot, n), n),
            }
        )
    return evidence, accuracy.digest(first)


def prefill(api, worker, work):
    rows = []
    for indices in (check.WAVE, check.WAVE[::-1]):
        gold, first = wave(worker, work, indices, 1, inspect=True)
        with api.front.observe() as calls:
            actual, picks = wave(worker, work, indices, check.GROUP, inspect=True)
        study.equal(actual, gold, "Private cache or full head")
        ev.check(first == picks, "Changed first token")
        rows.append(
            {
                "proof": gold,
                "joint": ev.fingerprint(actual),
                "first": first,
                "plans": calls.count("prompt_plan"),
                "heads": calls.count("shared_prompt_head"),
                "runs": [wave(worker, work, indices, n) for n in check.ORDER],
            }
        )
        print(
            "wave",
            indices[0],
            rows[-1]["heads"],
            [round(x["ns"] / 1e9, 3) for x in rows[-1]["runs"]],
            flush=True,
        )
    return rows


def timed(worker, work, indices, limit, *, ahead=None):
    prompts = [work[i].input_ids for i in indices]
    trace = []
    options = {}
    if ahead is not None:
        channel = SimpleQueue()
        options = {"prefill_ahead": ahead, "first_tokens": channel}
    worker._mask_trace = trace
    try:
        start = r.clock()
        outputs, _ = worker.generate_queue(prompts, limit, **options)
        end = r.clock()
    finally:
        worker._mask_trace = None
    items = []
    if ahead is not None:
        ev.check(
            channel.qsize() == len(indices)
            and [channel.get_nowait() for _ in indices]
            == [(j, ids[0]) for j, ids in enumerate(outputs)],
            "Wrong first-token delivery",
        )
    for i, ids, event in zip(indices, outputs, worker.events, strict=True):
        item = dict(event)
        for field in ("start_ns", "first_ns", "last_ns", "second_ns", "admit_ns"):
            if field in item:
                item[field] -= start
        item.update(position=i, tokens=len(ids), output_sha256=accuracy.digest(ids))
        items.append(item)
    return {
        **({"delivered": len(items)} if ahead is not None else {}),
        "limit": limit,
        "items": items,
        "total_ns": end - start,
        "steps": worker.queue_steps,
        "transitions": worker.transitions,
        "live_masks": [f"{v % 2**64:016x}" for v in trace],
        "full_head_rows": check.rows(worker.queue_steps, worker.transitions),
    }


@contextmanager
def prepared(a, *, extra=frozenset()):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    ev.check(not dest.exists(), "Use a new output directory")
    mixed = a.profile in check.MIXED
    ev.check(not (mixed and a.shared), "Mixed profiles always use shared tiles")
    refs = check.references(a, a.profile)
    _, ctrl, answers, sha = refs
    path = a.private / (a.profile + ".safetensors")
    ev.check(study.file_hash(path) == sha, "Changed packed weights")
    tok, work = many_run.inputs(a.root, answers, range(450))
    d = r.environment(
        [
            retrieval_check.source(n)
            for n in sorted(check.sources(a.profile, shared=a.shared) | extra)
        ]
    )
    d.update(
        profile=a.profile,
        control=ctrl["verified"],
        cache=sha,
        answers=answers["verified"],
        inputs=holdout.INPUT_SHA,
        capacity=2048,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    ring = a.profile == check.micro.PEER
    api.prepare_(model, rust_w3=ring)
    torch.cuda.reset_peak_memory_stats()
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        retain_prefill=True,
        rust_gate_kv=ring,
        rust_delta=True,
    ) as runner:
        ev.check(
            runner.predictor is None and runner.head is None,
            "Require raw full projection",
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl["traces"], "W3 or P4 control")
        start = r.clock()
        if mixed or a.shared:
            with api.front.observe(graph_only=True) as launches:
                worker = runner.batch(check.WIDTH, skip_idle=True, **check.PANELS)
            d["panels"] = check.PANELS
            d["calls"] = [
                name
                for name in launches
                if "panel_i8_" in name
                or name.startswith(("mixer_", "w3_", "p4_", "w2_"))
            ]
            study.equal(
                d["calls"],
                check.expected_calls(a.profile, answers),
                "40-layer graph",
            )
        else:
            worker = runner.batch(check.WIDTH, skip_idle=True)
        worker.set_prefill_group(check.GROUP)
        worker.enable_compact_tail()
        d.update(
            width=worker.width,
            tiers=[w.width for w in worker._tails],
            group=worker.prefill_group,
            prefill_bytes=runner.prefill_bytes,
            gate_kv_bytes=runner.gate_kv_bytes,
            delta_bytes=runner.delta_bytes,
            traces=ev.fingerprint(stamp),
            setup_ns=r.clock() - start,
        )
        print("ready", a.profile, d["tiers"], flush=True)
        yield dest, d, refs, worker, work, api
    if mixed:
        import h16_run

        w3 = importlib.import_module(api.__name__ + ".w3")
        d["restored"] = h16_run.matrix_digests(
            h16_run.matrices(model),
            lambda w: (api.microscale if w.bits == 4 else w3).audit_weights(w),
        )
        study.equal(d["restored"], answers["restored"], "Restored weights after queues")


@torch.inference_mode()
def run(a):
    with prepared(a) as (dest, d, refs, worker, work, api):
        labels = refs[2]["results"]
        d["waves"] = prefill(api, worker, work)
        worker.set_prefill_group(check.GROUP)
        d["checked_moves"] = {}
        d["full"] = fifo.proof(
            worker, work, labels, 0, True, checked_moves=d["checked_moves"]
        )
        d["runs"] = []
        for reverse in (False, True):
            segments = {}
            for tag, (_, _, limit) in check.fifo.SPLITS.items():
                indices = check.fifo.inputs(tag, 4 if reverse else 0)
                row = timed(worker, work, indices, limit)
                check.segment(row, labels, tag, reverse)
                segments[tag] = row
                print(
                    "timed",
                    reverse,
                    tag,
                    row["steps"],
                    round(row["total_ns"] / 1e9, 3),
                    flush=True,
                )
            d["runs"].append(segments)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(dest.with_suffix(".pending"), d)
    print(check.audit(d, refs, a.profile, a.git, shared=a.shared), flush=True)
    dest.with_suffix(".pending").rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.args(p)
    for key in ("root", "private", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=(*check.PROFILES, *check.MIXED))
    p.add_argument(
        "--shared",
        action="store_true",
        help="Also use 32-row tiles and the shared mixer on uniform profiles",
    )
    p.set_defaults(git=True)
    run(p.parse_args())
