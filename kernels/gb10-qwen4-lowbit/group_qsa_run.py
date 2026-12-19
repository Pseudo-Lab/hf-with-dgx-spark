"""Separate 32-way QSA from four eight-row calls on one full GB10 decoder."""

import argparse
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

import accuracy
import evidence as ev
import gpuwerk32_run as replay
import group_qsa_check as check
import predicated_run as experiment
import row_norm_run as norm
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


def capture(api, runner, group, *, rust=False, pack_exponents=False):
    cls = runner.attention.independent.Group
    moe = import_module(api.__name__ + ".moe")
    step = cls.append
    kv = moe.projections
    indices = {id(runner.text.layers[i].self_attn): i for i in check.LAYERS}
    calls = {"append": [], "kv": [], "capacity": runner.capacity, "requests": 32}

    def observe(panel, op, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            calls["append"].append([indices[id(op)], panel.width])
        return step(panel, op, *args, **kwargs)

    def project(op, x, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            calls["kv"].append([indices[id(op)], len(x)])
        return kv(op, x, *args, **kwargs)

    with (
        patch.object(cls, "append", observe),
        patch.object(moe, "projections", project),
    ):
        worker, row = norm.capture(
            api,
            runner,
            True,
            group_qsa=group,
            rust_group_qsa=rust,
            pack_exponents=pack_exponents,
        )
    check.layout(calls, group)
    row["qsa"] = calls
    return worker, row


def seed(workers, positions, gen):
    # Both timed model runs are over. The two benchmark-only caches can
    # now be used as scratch space without allocating a second full set.
    left, right = workers.values()
    for worker in (left, right):
        worker.positions.copy_(positions)
        worker._check_columns()
    for i in check.LAYERS:
        for part, target in zip(left.parts, right.parts, strict=True):
            for name in check.FIELDS[1:]:
                x = getattr(part.indexed[i], name)
                y = getattr(target.indexed[i], name)
                x.normal_(generator=gen)
                if name in ("keys", "values"):
                    dead = (
                        torch.arange(2048, device=x.device)[None, None, :, None]
                        > part.positions[:, None, None, None]
                    )
                    x.masked_fill_(dead, float("nan"))
                y.copy_(x)


def proof(workers, outputs):
    def item(worker, name, layer):
        if name == "output":
            return torch.cat(outputs[worker][layer])
        return torch.cat([getattr(p.indexed[layer], name) for p in worker.parts])

    results = []
    for i in check.LAYERS:
        row = {}
        for field in check.FIELDS:
            x, y = [item(w, field, i) for w in workers.values()]
            ev.check(
                torch.equal(x.view(torch.int16), y.view(torch.int16)),
                "Different QSA tensor " + field,
            )
            if field == "output":
                ev.check(torch.isfinite(x).all().item(), "Non-finite result")
            row[field] = [accuracy.checksum(v) for v in (x, y)]
        results.append(row)
    return results


def isolated(
    api,
    runner,
    workers,
    length,
    *,
    order=check.ORDER,
    layout=check.positions,
    scope=None,
):
    batch = import_module(api.__name__ + ".batch")
    gen = torch.Generator(device=runner.device).manual_seed(662 + length)
    pos = layout(length)
    positions = torch.tensor(pos, device=runner.device, dtype=torch.long)
    seed(workers, positions, gen)
    x = torch.randn(
        (10, 32, 1, 2048), device=runner.device, dtype=torch.bfloat16, generator=gen
    )
    theta = runner.text.rotary_emb(x[0], positions.view(1, 32, 1))
    angles = tuple(zip(*(a.split(8) for a in theta), strict=True))

    def compute(worker):
        return {
            i: batch._int8_attention(
                worker,
                i,
                runner.text.layers[i].self_attn,
                True,
                x[k].split(8),
                angles,
                worker.stripes,
            )
            for k, i in enumerate(check.LAYERS)
        }

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), api.front.paired_panel(True, mixed=True):
        outputs = {}
        graphs = {}
        for name, worker in workers.items():
            with scope(name) if scope is not None else nullcontext():
                compute(worker)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    outputs[worker] = compute(worker)
            g.replay()
            graphs[name] = g
        # The new K/V overwrite the same reserved position every time.
        # The four-row tail update is idempotent at a fixed position.
        before = proof(workers, outputs)
        trials = []
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(16):
            pair = []
            for name in order[:: 1 if i % 2 == 0 else -1]:
                a.record()
                graphs[name].replay()
                b.record()
                b.synchronize()
                pair.append([name, round(a.elapsed_time(b) * 1e6)])
            trials.append(pair)
        ev.check(proof(workers, outputs) == before, "Changed repeated QSA result")
    return {
        "proof": before,
        "trials": trials,
        "positions": pos,
        "inputs": accuracy.checksum(x),
        "cos": accuracy.checksum(theta[0]),
        "sin": accuracy.checksum(theta[1]),
    }


def exercise(api, runner, d, samples, prompts, gold):
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = capture(api, runner, tag == "group")
        d["arms"][tag] = row
        print("captured", tag, len(row["qsa"]["append"]), flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)
    d["micro"] = []
    for length in check.LENGTHS:
        row = isolated(api, runner, workers, length)
        d["micro"].append(row)
        print("isolated", length, check.micro(row, length), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
