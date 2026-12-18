"""Time complete attention projections on one captured 32-request step.

Strong references keep the inputs and all original outputs live across graph
capture. Their bytes never leave this process apart from the output digests.
"""

from importlib import import_module
from unittest.mock import patch

import torch

import accuracy
import evidence as ev
import gpuwerk32_run as replay
import packed_queue_check as queue
import paired_panel_check as check
import study


def flatten(tensors):
    return torch.cat([x.flatten() for x in tensors])


def eager(rows):
    expected = []
    for (_, x, *ops), values in rows:
        ops = [op for op in ops if op is not None]
        for op, captured in zip(ops, values, strict=True):
            w = op.packed.reference().view(-1, x.size(-1))
            y = torch.cat([torch.nn.functional.linear(t, w) for t in x.split(1)])
            ev.check(
                y.shape == captured.shape
                and torch.equal(y.view(torch.int16), captured.view(torch.int16)),
                "Single-row PyTorch projection mismatch",
            )
            expected.append(y)
    return flatten(expected)


def capture(panel, rows):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for args, _ in rows:
            panel.project(*args)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        dst = [z for args, _ in rows for z in panel.project(*args)]
    return graph, dst


def measure(api, panel, rows, *, previous=None, mixed=False):
    expected = flatten([z for _, out in rows for z in out])
    ev.check(
        torch.isfinite(expected).all() and expected.abs().max() > 0, "Invalid baseline"
    )
    row = {
        "count": len(rows),
        "elements": expected.numel(),
        "expected": accuracy.checksum(expected),
        "linear": accuracy.checksum(eager(rows)),
        "checks": {},
        "order": check.ORDER,
        "ns": [],
    }
    graphs = {}
    for tag in "AB":
        source = rows
        if tag == "A" and previous is not None:
            source = [((previous, *args[1:]), out) for args, out in rows]
        with api.front.paired_panel(
            previous is not None or mixed or tag == "B",
            mixed=mixed and (previous is not None or tag == "B"),
        ):
            graph, dst = capture(panel, source)
        for z in dst:
            z.view(torch.int16).fill_(-1)
        graph.replay()
        row["checks"][tag] = accuracy.checksum(flatten(dst))
        graphs[tag] = (graph, dst)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in (0, 1)]
    for tag in check.ORDER:
        graph, dst = graphs[tag]
        for z in dst:
            z.fill_(float("nan"))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        row["ns"].append(round(start.elapsed_time(stop) * 1e6))
        ev.check(
            torch.equal(flatten(dst).view(torch.int16), expected.view(torch.int16)),
            "Paired projection replay mismatch",
        )
    return row


def benchmark(
    api, runner, prompts, baseline, *, previous=None, mixed=False, probe=None
):
    # A previous binding selects a PTX-only comparison. Keep both kernels
    # on the specified operand type and the same launch grid in this case.
    panel = import_module(api.__name__ + ".int8_panel")
    targets = {k: [] for k in check.COUNTS}
    old = panel.project

    def keep(binding, x, first, second=None):
        args = (binding, x, first, second)
        out = old(*args)
        if torch.cuda.is_current_stream_capturing():
            key = (
                "qkvz"
                if second is not None
                else "query"
                if x.size(-1) == 2048
                else "output"
            )
            targets[key].append((args, out))
        return out

    with patch.object(panel, "project", keep), api.front.paired_panel(False):
        worker = runner.batch(32, skip_idle=True, **queue.PANELS).set_prefill_group(
            queue.GROUP
        )
    study.equal(
        {k: len(v) for k, v in targets.items()},
        check.COUNTS,
        "Changed projection count",
    )
    proof, schedule = replay.proof(worker, prompts[:32], check.profile.STEPS + 1)
    study.equal(
        proof, baseline["samples"][0]["serial"], "Wrong retained activation set"
    )
    result = {"proof": proof, "schedule": schedule, "timing": {}}
    for key, rows in targets.items():
        row = measure(api, panel, rows, previous=previous, mixed=mixed)
        result["timing"][key] = row
        if probe is not None:
            probe(api, panel, key, rows)
        print(key, check.compare(row, key), flush=True)
    check.check(result, baseline)
    return result
