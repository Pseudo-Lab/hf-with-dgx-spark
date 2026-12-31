"""Replay the same W3 routes, inspect all labels, then time uninstrumented graphs."""

import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import accuracy
import column_tiles_check as check
import evidence as ev
import gpuwerk32_run as replay
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide32
import vocab32_run as model_run


@contextmanager
def retain(api, panels, nodes):
    project = api.front._packed_tiles
    gather = api.front._gather

    def keep(x, w, jobs, book, out, *, vectors=False):
        if torch.cuda.is_current_stream_capturing():
            ev.check(vectors and jobs.shape == (256, 33), "Different expert layout")
            panels.append((x, w, jobs, book, out))
        return project(x, w, jobs, book, out, vectors=vectors)

    def watch(binding, labels, live=None, *, tile=8, activation=None):
        if (
            torch.cuda.is_current_stream_capturing()
            and labels.shape == (32, 8)
            and tile == 32
        ):
            ev.check(live is not None, "Missing active mask")
            nodes.append((labels, live))
        return gather(binding, labels, live, tile=tile, activation=activation)

    with (
        patch.object(api.front, "_packed_tiles", keep),
        patch.object(api.front, "_gather", watch),
    ):
        yield


def proof(api, runner, d, prompts, gold, tag, worker, nodes):
    ev.check(len(nodes) == 40, "Expected forty labels per step")
    plan = worker._state_plan
    step = plan.replay
    bank = nodes[0][0].new_empty(511, 40, 32, 8)
    masks = nodes[0][1].new_empty(511, 40, 1)
    n = 0

    def observe(graph):
        nonlocal n
        step(graph)
        torch.stack([x[0] for x in nodes], out=bank[n])
        torch.stack([x[1] for x in nodes], out=masks[n])
        n += 1

    # These additional reads are outside the captured graph. They are
    # used in the proof run only, never inside the speed measurement.
    with patch.object(plan, "replay", observe):
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    ev.check(n == 511, "Missing replay")
    alive = masks.cpu().numpy().astype("uint64") & 0xFFFFFFFF
    rows = bank.cpu().numpy()
    ev.check(
        np.all(alive == 0xFFFFFFFF)
        and 0 <= rows.min()
        and rows.max() < 256
        and np.all(np.diff(np.sort(rows, axis=3), axis=3) > 0),
        "Expected 32 live requests and eight experts each",
    )
    hist = []
    for t in rows:
        counts = np.stack([np.bincount(layer.ravel(), minlength=256) for layer in t])
        hist.append(np.bincount(counts.ravel(), minlength=33).tolist())
    data = {
        "sha256": hashlib.sha256(rows.astype("uint8").tobytes()).hexdigest(),
        "live": int(alive.size),
        "histograms": hist,
    }
    check.distribution(data)
    if "routes" not in d:
        d["routes"] = data
    ev.check(d["routes"] == data, "Different expert choices")


def projection(api, panels, plans, *, selector=None, order=check.ORDER):
    ev.check(tuple(plans) == order, "Wrong pair of expert kernels")
    if selector is None:
        selector = api.front._column_tiles
    expected = torch.stack([p[-1] for p in panels])
    ev.check(
        len(panels) == 40
        and torch.isfinite(expected).all()
        and expected.abs().max() > 0,
        "Invalid BF16 projection",
    )
    target = torch.empty_like(expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    outputs = {}
    for tag, plan in plans.items():
        graph = torch.cuda.CUDAGraph()
        # This probe owns its stream and graph, just like the full runner.
        # Verify the device outside capture. Only authorize the known set
        # of retained projections, then restore the caller's context.
        ev.check(
            api.checks.supported(target.device) and not api.checks._CAPTURING.get(),
            "Cannot start an isolated projection graph",
        )
        with selector(plan), torch.cuda.graph(graph, stream=stream):
            token = api.checks._CAPTURING.set(True)
            try:
                for (x, w, jobs, book, _), y in zip(
                    panels, target.unbind(), strict=True
                ):
                    api.front._packed_tiles(x, w, jobs, book, y, vectors=True)
            finally:
                api.checks._CAPTURING.reset(token)
        graphs[tag] = graph
        target.fill_(float("nan"))
        graph.replay()
        ev.check(
            torch.equal(target.view(torch.int16), expected.view(torch.int16)),
            "Different expert tile",
        )
        outputs[tag] = accuracy.checksum(target)
        graph.replay()
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    trials = []
    for i in range(16):
        times = []
        for tag in order[:: 1 if i % 2 == 0 else -1]:
            target.fill_(float("nan"))
            a.record()
            graphs[tag].replay()
            b.record()
            b.synchronize()
            times.append([tag, round(a.elapsed_time(b) * 1e6)])
            ev.check(
                torch.equal(target.view(torch.int16), expected.view(torch.int16)),
                "Different timed output",
            )
        trials.append(times)
    return {
        "expected": accuracy.checksum(expected),
        "outputs": outputs,
        "trials": trials,
    }


def exercise(api, runner, d, samples, prompts, gold):
    workers = {}
    plans = {}
    for tag in check.ORDER:
        panels, nodes = [], []
        with retain(api, panels, nodes):
            worker, row = model_run.capture(
                api,
                runner,
                wide32.settings("p8-wide"),
                vector=True,
                tiles=True,
                record_routes=True,
                column=tag == "column",
            )
        ev.check(len(panels) == 80, "Missing projections")
        workers[tag] = worker
        plan = plans[tag] = worker._column_plan
        row["column_bytes"] = 0 if plan is None else plan.nbytes
        d["arms"][tag] = row
        print("capture", tag, row["expert_grid"][:2], flush=True)
        proof(api, runner, d, prompts, gold, tag, worker, nodes)
    # Both code paths consume the very same final live activation buffers.
    d["projection"] = {
        side: projection(api, panels[i::2], plans) for i, side in enumerate(check.SIDES)
    }
    print("projection", check.projection(d["projection"]), flush=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        model_run.clean(worker)
        wide32.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
