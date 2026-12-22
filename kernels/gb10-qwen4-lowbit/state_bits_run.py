"""Measure reversible exponent windows in a full C32 graph and six-layer sequences."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch

import evidence as ev
import gpuwerk32_run as replay
import predicated_run as experiment
import row_norm_run as norm
import state_bits_check as check
import state_period_run as period
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


class Step:
    def __init__(self, seq, ops, t):
        self.seq, self.ops, self.t = seq, ops, t

    def replay(self):
        s, t = self.seq, self.t
        for i, (op, mat) in enumerate(zip(self.ops, s.states, strict=True)):
            op.launch(
                s.qkv[t, i], s.ab[t, i], mat, s.outputs[t, i], s.coeff[i], s.sigmoid
            )


def capture(seq, packed):
    with seq.api.rust_batch_state(
        period=8, warps=16, vector=True, pack_exponents=packed
    ):
        plan = seq.api.batch_delta.plan(seq.device)
    ops = [plan.bind(s) for s in seq.states]
    parts = [Step(seq, ops, t) for t in range(seq.steps)]

    def launch():
        for part in parts:
            plan.replay(part)
        ev.check(plan.packed and not plan.depth, "Incomplete last period")
        plan.finish()

    stream = torch.cuda.Stream()
    seq.reset()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    seq.reset()
    return (
        graph,
        plan,
        {
            "calls": dict(plan.calls),
            "extra_bytes": plan.nbytes,
            "observed": seq.verify(graph),
            "matches": 0,
        },
    )


def isolated(api, n):
    seq = period.Sequence(api, n, extended=True)
    _, _, triton = seq.prepare(check.period.BASE)
    result = {
        "positions": n,
        "counts": check.period.counts(n, seq.steps),
        "inputs": seq.inputs(),
        "reference": triton["observed"],
        "checks": {},
        "trials": [],
    }
    graphs = {}
    for tag in check.ORDER:
        graph, plan, item = capture(seq, tag == "packed")
        graphs[tag] = graph, plan
        result["checks"][tag] = item
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(16):
        trial = []
        for tag in check.ORDER[:: 1 if i % 2 == 0 else -1]:
            seq.reset()
            start.record()
            graphs[tag][0].replay()
            stop.record()
            stop.synchronize()
            trial.append([tag, round(start.elapsed_time(stop) * 1e6)])
            seq.compare()
            result["checks"][tag]["matches"] += 1
        result["trials"].append(trial)
    return result


def proof(api, runner, d, prompts, gold, tag, worker):
    plan = worker._state_plan
    ev.check(plan.pack_exponents == (tag == "packed"), "Wrong state layout")
    if not plan.pack_exponents:
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
        return
    # Inspect exactly the first 16 padding words per head after each
    # complete write. The callback never enters the timed loop.
    step = plan.replay
    raw = []

    def observe(graph):
        step(graph)
        if plan.packed and plan.depth == 0:
            metadata = torch.stack(
                [r[:6, :, :, 257:260].view(torch.int32) for _, r in plan.buffers]
            )
            ev.check(metadata.shape == (120, 6, 8, 32, 3), "Wrong metadata shape")
            words = metadata.permute(0, 2, 3, 1, 4).reshape(120, 8, 32, 18)
            tags = words[..., :16].contiguous().view(torch.uint8)
            literal = tags.eq(255)
            ev.check((literal | tags.le(240)).all().item(), "Noncanonical exponent tag")
            raw.append(literal.sum().item())

    with patch.object(plan, "replay", observe):
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    d["raw"] = raw
    print("logical bytes", check.volume(raw), flush=True)


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(runner.attention.batch_delta.__file__).with_name("device.ptx")
    d["attention_ptx"] = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(d["attention_ptx"] == check.ATTN, "Wrong attention PTX")
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = norm.capture(
            api, runner, True, pack_exponents=tag == "packed"
        )
        d["arms"][tag] = row
        print("captured", tag, row["delta_grid"], flush=True)
    for tag, worker in workers.items():
        proof(api, runner, d, prompts, gold, tag, worker)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)
    del worker, workers
    d["micro"] = []
    refs = ev.read(check.period.OUTPUT.parent / "state-horizon/result.json")["groups"]
    for n, ref in zip(check.period.SLOTS, refs, strict=True):
        result = isolated(runner.attention, n)
        print("isolated", n, check.micro(result, ref, n), flush=True)
        d["micro"].append(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
