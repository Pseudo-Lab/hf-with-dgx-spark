"""Isolate the FMA operand type with equal grids, then time full W3 decode."""

import argparse
from pathlib import Path

import torch

import evidence as ev
import gpuwerk32_run as replay
import mixed_panel_check as check
import paired_panel_run as micro
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide32
import vocab32_run as model_run


def matched(api, panel, key, rows):
    # Only the direct and widened kernels use these handles. Both implementations
    # cover four output channels per warp, without communication across warps.
    binding = rows[0][0][0]
    ev.check(all(args[0] is binding for args, _ in rows), "Mixed bindings")
    context, handles, launch = binding
    names = {id(handles[n]): n for n in panel.PAIRED + panel.MIXED}
    grid = []

    def observe(fn, blocks, threads, *args, rows=1, control=None):
        name = names[id(fn)]
        count = 32 if key == "output" else 64
        ev.check(
            rows == 1
            and blocks * threads == 8 * check.panels.ROWS[key]
            and control is None,
            "Wrong attention geometry",
        )
        target = blocks * threads // count
        if torch.cuda.is_current_stream_capturing():
            grid.append([name, target, count])
        return launch(fn, target, count, *args)

    observed = [(((context, handles, observe), *args[1:]), out) for args, out in rows]
    result = micro.measure(api, panel, observed, mixed=True)
    result["grid"] = grid
    return result


def exercise(api, runner, d, samples, prompts, gold):
    d["matched"] = {}

    def keep(api, panel, key, rows):
        d["matched"][key] = matched(api, panel, key, rows)

    d["projections"] = micro.benchmark(
        api, runner, prompts, samples, mixed=True, probe=keep
    )
    check.controls(d["matched"], d["projections"])
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = model_run.capture(
            api,
            runner,
            wide32.settings("p8-wide"),
            vector=True,
            tiles=True,
            record_routes=True,
            mixed=tag == "direct",
        )
        d["arms"][tag] = row
        print("graph", tag, row["attention_grid"][:2], flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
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
