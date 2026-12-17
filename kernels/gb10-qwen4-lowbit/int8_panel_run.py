"""Matched 16-versus-32 row INT8 projections on the full compressed model."""

import argparse
from pathlib import Path

import torch

import accelerated
import accuracy
import boundary
import dash_run as dash
import evidence as ev
import holdout
import int8_panel_check as check
import many_run
import record as r
import retrieval_check
import search_check
import study


def trial(api, runner, work, serial, w, tile, step):
    indices = list(range(w))
    if step >= 2:
        indices.reverse()
    xs = [work[j].input_ids for j in indices]
    accelerated.release()
    torch.cuda.reset_peak_memory_stats()
    before = r.clock()
    with api.front.observe(graph_only=True) as launches:
        worker = runner.batch(w, attn_tile=tile)
    calls = [x for x in launches if "panel_i8_" in x]
    ev.check(calls == check.calls(w, tile), "Wrong INT8 capture")
    worker.set_prefill_group(check.queue.GROUP)
    setup = r.clock() - before
    print("proof", w, tile, step, len(calls), flush=True)
    ids, mats = worker.generate(xs, check.COUNT, fixed=True, output_logits=True)
    traces = []
    for j, x, tokens, rows, slot in zip(
        indices, xs, ids, mats, worker.slots, strict=True
    ):
        n = x.size(1) + check.COUNT - 1
        ev.check(
            n == slot.length == int(slot.position.item()), "Invalid attention slot"
        )
        raw = torch.cat(rows).view(check.COUNT, ev.V).float()
        scores = raw.clone()
        scores[:, list(ev.EOS)] = -torch.inf
        stamp = r.cache_stamp(r.from_runner(slot, n), n)
        result = boundary.stats(tokens, raw, scores, x, stamp)
        result["ids_sha256"] = accuracy.digest(x[0].tolist())
        study.equal(result, serial[j], "Changed packed panel output or state")
        traces.append(result)
    del mats, rows, scores, raw
    start = r.clock()
    timed, _ = worker.generate(xs, check.COUNT, fixed=True)
    end = r.clock()
    study.equal(timed, ids, "Timed token mismatch")
    arrivals = worker.arrivals
    ev.check(len(arrivals) == check.COUNT, "Missing receipt")
    clocks = {
        "width": w,
        "tile": tile,
        "order": indices,
        "prefill": worker.prefill_group,
        "setup_ns": setup,
        "calls": calls,
        "peak": torch.cuda.max_memory_allocated(),
        "proof": ev.fingerprint(traces),
        "outputs": [accuracy.digest(t) for t in timed],
        "first_ns": arrivals[0] - start,
        "total_ns": end - start,
        "decode_ns": arrivals[-1] - arrivals[0],
    }
    print(
        "timed",
        w,
        tile,
        step,
        round(w * (check.COUNT - 1) * 1e9 / clocks["decode_ns"], 3),
        flush=True,
    )
    return clocks


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.private / (a.profile + ".safetensors")
    dest = a.folder / (a.profile + ".json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    ev.check(not dest.exists(), "Use a new output")
    refs = check.queue.references(a, a.profile)
    _, ctrl, answers, sha = refs
    ev.check(study.file_hash(path) == sha, "Changed compressed weights")
    tok, work = many_run.inputs(a.root, answers, check.POSITIONS)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ctrl["verified"],
        cache=sha,
        answers=answers["verified"],
        inputs=holdout.INPUT_SHA,
        positions=list(check.POSITIONS),
        capacity=2048,
        count=check.COUNT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    ring = a.profile == check.queue.micro.PEER
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=ring)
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
            runner.head is None and runner.predictor is None,
            "Use full greedy projections",
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl["traces"], "Existing W3 or P4 traces")
        d.update(
            traces=ev.fingerprint(stamp),
            prefill_bytes=runner.prefill_bytes,
            gate_kv_bytes=runner.gate_kv_bytes,
            delta_bytes=runner.delta_bytes,
            int8_copy_bytes=runner.signed_bytes,
            serial=[],
            runs={},
        )
        print("control", a.profile, flush=True)
        for i, x in enumerate(work):
            row = boundary.candidate(runner, x, check.COUNT)
            row["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
            d["serial"].append(row)
            if (i + 1) % 32 == 0:
                print("serial", i + 1, flush=True)
        for width in check.SLOTS:
            results = []
            for i, tile in enumerate(check.ORDER):
                results.append(trial(api, runner, work, d["serial"], width, tile, i))
                r.save(dest.with_suffix(".partial"), dict(d, current=results))
            d["runs"][str(width)] = results
            print(
                "width", width, check.crossover(results, width, d["serial"]), flush=True
            )
    d["verified"] = ev.fingerprint(d)
    r.save(dest.with_suffix(".partial"), d)
    check.audit(d, refs, a.profile, a.git)
    dest.with_suffix(".partial").rename(dest)
    print("verified", a.profile, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.queue.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.queue.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
