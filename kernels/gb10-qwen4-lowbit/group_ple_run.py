"""C32 end-to-end and isolated PLE/RoPE comparisons using Qwen 4 on GB10."""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

import accuracy
import evidence as ev
import gpuwerk32_run as replay
import group_ple_check as check
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


def rotary(runner):
    x = torch.zeros(32, 1, 2048, dtype=torch.bfloat16, device=runner.device)
    op = runner.text.rotary_emb
    actual = []
    reference = []
    for positions in torch.arange(2048, device=runner.device).split(32):
        rows = [
            op(t, p.view(1, 1, 1))
            for t, p in zip(x.split(1), positions.split(1), strict=True)
        ]
        reference.append(torch.stack([torch.cat(r) for r in zip(*rows, strict=True)]))
        actual.append(torch.stack(op(x, positions.view(1, 32, 1))))
    a, b = map(torch.stack, (reference, actual))
    ev.check(
        torch.equal(a.view(torch.int16), b.view(torch.int16)),
        "Changed rotary positions",
    )
    return {
        "shape": list(a.shape),
        "per_slot": accuracy.checksum(a),
        "grouped": accuracy.checksum(b),
    }


def capture(api, runner, group):
    context, handles, run = runner.front
    ids = {id(v): k for k, v in handles.items() if k.startswith("ple_independent_")}
    launches = []

    def observe(fn, blocks, threads, *tensors, rows=1, control=None):
        if id(fn) in ids and torch.cuda.is_current_stream_capturing():
            launches.append([ids[id(fn)], blocks, rows, threads, len(tensors)])
        return run(fn, blocks, threads, *tensors, rows=rows, control=control)

    with patch.object(runner, "front", (context, handles, observe)):
        worker, row = prep.capture(
            api,
            runner,
            wide.settings("p8-wide"),
            vector=True,
            tiles=True,
            record_routes=True,
            mixed=True,
            group_ple=group,
        )
    check.layout(launches, group)
    row["ple"] = launches
    return worker, row


def histories(worker):
    return [
        torch.cat([slot.private.get_conv_state(1, i) for slot in worker.slots])
        for i in (1, 2)
    ]


def isolated(api, runner, workers):
    # We have already finished all model measurements. Use the final states
    # only as starting points; these temporary graphs must not serve requests.
    lex = import_module(api.__name__ + ".lexical")
    batch = import_module(api.__name__ + ".batch")
    layer = runner.text.layers[1].ple
    rng = torch.Generator(device=runner.device).manual_seed(641)
    x = torch.randn(
        (32, 1, 8192), device=runner.device, dtype=torch.bfloat16, generator=rng
    )
    x[0].fill_(-0.0)
    x[1] *= 2**-127
    x[2, ::2] *= 2**6
    parts = x.split(8)

    def compare(pairs):
        ref, new = pairs
        ev.check(
            torch.equal(
                ref.contiguous().view(torch.int16), new.contiguous().view(torch.int16)
            ),
            "Different PLE or RoPE bits",
        )
        return [accuracy.checksum(ref), accuracy.checksum(new)]

    def compare_all(values):
        return [compare(p) for p in zip(*values, strict=True)]

    def read():
        return [histories(v) for v in workers.values()]

    before = compare_all(read())
    graphs = {}
    outputs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def calculate(w):
        plan = w._group_ple
        if plan is None:
            emb, angles = zip(*(batch._start(p) for p in w.parts), strict=True)
            y = [
                lex.independent(p.slots, layer, a, p.tokens)
                for p, a in zip(w.parts, parts, strict=True)
            ]
        else:
            emb, angles = plan.start(w)
            y = plan.forward(w, layer, parts)
        return (*emb, *(a for pair in angles for a in pair), *y)

    ids = torch.randint(248320, (32, 1), generator=rng, device=runner.device)
    positions = torch.arange(32, device=runner.device) * 59
    for tag, w in workers.items():
        w.tokens.copy_(ids)
        w.positions.copy_(positions)
        graph = torch.cuda.CUDAGraph()
        ev.check(
            api.checks.supported(x.device) and not api.checks._CAPTURING.get(),
            "Unexpected graph owner",
        )
        token = api.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                outputs[tag] = calculate(w)
        finally:
            api.checks._CAPTURING.reset(token)
        graphs[tag] = graph
    trials = []
    proof = []
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(16):
        ids.random_(0, 248320, generator=rng)
        ids[i] = 248044
        ids[31 - i] = 248046
        times = []
        for tag in check.ORDER[:: 1 if i % 2 == 0 else -1]:
            workers[tag].tokens.copy_(ids)
            a.record()
            graphs[tag].replay()
            b.record()
            b.synchronize()
            times.append([tag, round(a.elapsed_time(b) * 1e6)])
        trials.append(times)
        proof.append(compare_all(outputs.values()) + compare_all(read()))
    return {"before": before, "proof": proof, "trials": trials}


def exercise(api, runner, d, samples, prompts, gold):
    d["rotary"] = rotary(runner)
    workers = {}
    for tag in check.ORDER:
        workers[tag], d["arms"][tag] = capture(api, runner, tag == "grouped")
        print("captured", tag, d["arms"][tag]["ple"], flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)
    d["micro"] = isolated(api, runner, workers)
    print("isolated", check.micro(d["micro"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
