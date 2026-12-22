"""Measure attention, expert or residual mixer grouping on a packed model."""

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


def trial(api, runner, work, serial, w, tile, step, profile=None, *, mixer=False):
    indices = list(range(w))
    if step >= 2:
        indices.reverse()
    xs = [work[j].input_ids for j in indices]
    accelerated.release()
    torch.cuda.reset_peak_memory_stats()
    before = r.clock()
    with api.front.observe(graph_only=True) as launches:
        if mixer:
            worker = runner.batch(
                w,
                attn_tile=32,
                expert_tile=32,
                rust_mixer=tile in ("shared", "compact"),
                compact_jobs=tile == "compact",
            )
        elif profile is not None:
            worker = runner.batch(w, attn_tile=32, expert_tile=tile)
        else:
            worker = runner.batch(w, attn_tile=tile)
    calls = [
        x
        for x in launches
        if x == "compact_tiles"
        or "panel_i8_" in x
        or x.startswith("mixer_")
        or (profile is not None and x.startswith(("w3_", "p4_", "w2_")))
    ]
    ev.check(
        calls == check.graph_calls(w, tile, profile, mixer=mixer),
        "Wrong attention, mixer or expert capture",
    )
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


def fanout(api, runner, profile, part, copies):
    """Isolate one captured router table and its packed projection at 128 rows."""
    w = getattr(runner.text.layers[check.LAYER].mlp.experts, part)
    _, m, k = w.shape
    dev = w.low.device
    labels = torch.tensor(check.labels(copies), device=dev, dtype=torch.long).view(
        128, 8
    )
    x = torch.randn(
        128 if k == 2048 else 1024,
        k,
        device=dev,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=dev).manual_seed(741 + k),
    )
    graphs = {}
    keys = {}
    outputs = {}
    row = {
        "part": part,
        "layer": check.LAYER,
        "copies": copies,
        "input": accuracy.checksum(x),
        "router": accuracy.checksum(labels),
        "replays": check.REPLAYS,
        "runs": [],
    }

    def launch(tile):
        mapped = api.front._gather(runner.front, labels, tile=tile)
        if profile == check.queue.micro.PEER:
            return api.kernels.fragments.project(x, w, labels, mapped=mapped)
        return api.microscale.project(x, w, labels, mapped=mapped)

    for tile in (8, 32):
        launch(tile)
        graph = torch.cuda.CUDAGraph()
        with api.front.observe(graph_only=True) as hits, torch.cuda.graph(graph):
            token = api.checks._CAPTURING.set(True)
            try:
                out = launch(tile)
            finally:
                api.checks._CAPTURING.reset(token)
        ev.check(hits == [check.kernel(profile, part, tile)], "Wrong packed projection")
        graph.replay()
        ev.check(
            out.shape == (1024, m) and torch.isfinite(out).all().item(),
            "Bad projected values",
        )
        keys[str(tile)] = accuracy.checksum(out)
        graphs[tile] = graph
        outputs[tile] = out
    row["output"] = keys
    ev.check(
        torch.equal(outputs[8].view(torch.int16), outputs[32].view(torch.int16)),
        "Expert tile drift",
    )
    for tile in check.MICRO_ORDER:
        left, right = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        left.record()
        for _ in range(check.REPLAYS):
            graphs[tile].replay()
        right.record()
        right.synchronize()
        row["runs"].append({"tile": tile, "ms": left.elapsed_time(right)})
    for tile, out in outputs.items():
        ev.check(accuracy.checksum(out) == keys[str(tile)], "Changed replay")
    return row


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
    a.packed_mixer = a.packed_mixer or a.compact_jobs
    expert_profile = a.profile if a.packed_tiles or a.packed_mixer else None
    mixers = None
    if a.packed_mixer:
        d["comparison"] = "compact-jobs" if a.compact_jobs else "packed-mixer"
        mixers = check.signed_weights(
            a.panel.parent / "packed-mixer" if a.compact_jobs else a.folder,
            refs[0],
            a.git,
        )
    if a.packed_tiles:
        d["comparison"] = "packed-tiles"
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
        if a.packed_mixer:
            paths = [
                op
                for layer in runner.text.layers
                for op in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
            ]
            paths.append(runner.text.hyper_connection_mixer)
            d["mixers"] = [
                [
                    accuracy.checksum(m.packed.reference())
                    for m in (op.input_mix_weight_down, op.input_mix_weight_up)
                ]
                for op in paths
            ]
            study.equal(d["mixers"], mixers, "Same 81 INT8 mixer pairs")
        print("control", a.profile, flush=True)
        for i, x in enumerate(work):
            row = boundary.candidate(runner, x, check.COUNT)
            row["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
            d["serial"].append(row)
            if (i + 1) % 32 == 0:
                print("serial", i + 1, flush=True)
        for width in check.SLOTS:
            results = []
            for i, tile in enumerate(
                check.order(
                    a.packed_tiles, mixer=a.packed_mixer, compact=a.compact_jobs
                )
            ):
                results.append(
                    trial(
                        api,
                        runner,
                        work,
                        d["serial"],
                        width,
                        tile,
                        i,
                        expert_profile,
                        mixer=a.packed_mixer,
                    )
                )
                r.save(dest.with_suffix(".partial"), dict(d, current=results))
            d["runs"][str(width)] = results
            print(
                "width",
                width,
                check.crossover(
                    results,
                    width,
                    d["serial"],
                    expert_profile,
                    mixer=a.packed_mixer,
                    compact=a.compact_jobs,
                ),
                flush=True,
            )
        if a.packed_tiles:
            d["fanout"] = [
                fanout(api, runner, a.profile, part, copies)
                for part, copies in check.CASES
            ]
            print("projections", check.fanout(d["fanout"]), flush=True)
    d["verified"] = ev.fingerprint(d)
    r.save(dest.with_suffix(".partial"), d)
    check.audit(
        d,
        refs,
        a.profile,
        a.git,
        experts=a.packed_tiles,
        mixers=mixers,
        compact=a.compact_jobs,
    )
    dest.with_suffix(".partial").rename(dest)
    print("verified", a.profile, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.queue.args(p)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--compact-jobs",
        action="store_true",
        help="Hold all shared weights fixed and compact occupied expert jobs on the GPU",
    )
    choice.add_argument(
        "--packed-mixer",
        action="store_true",
        help="Hold attention and experts at 32 and vary residual mixing",
    )
    choice.add_argument(
        "--packed-tiles",
        action="store_true",
        help="Hold attention at 32 and vary expert grouping",
    )
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.queue.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
