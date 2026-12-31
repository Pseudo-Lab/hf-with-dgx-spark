"""Measure the Rust schedule separately from interleaving and payload order."""

import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

import evidence as ev
import gpuwerk32_run as replay
import group_qsa_run as group
import long_first_check as check
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


@contextmanager
def option(runner, tag):
    # The disabled partition still executes the same instructions
    # with both heads adjacent. No valid position can reach 2048.
    if tag == "adjacent":
        group_module = runner.attention.independent.grouped
        token = group_module._CUTOFF.set(2048)
        try:
            yield
        finally:
            group_module._CUTOFF.reset(token)
    else:
        ev.check(tag in check.ORDER, "Unexpected plan")
        with runner.attention.long_first(tag == "long"):
            yield


def capture(api, runner, tag):
    m = runner.attention.membership
    launch = m._launch
    grid = []
    f = m._loaded(runner.device)
    names = {int(f[x]): x for x, *_ in check.GRID.values()}

    def observe(fn, blocks, threads, *tensors, rows=1, planes=1, control=None):
        if int(fn) in names and torch.cuda.is_current_stream_capturing():
            grid.append(
                [names[int(fn)], blocks, rows, planes, threads, len(tensors), control]
            )
        return launch(
            fn, blocks, threads, *tensors, rows=rows, planes=planes, control=control
        )

    with patch.object(m, "_launch", observe), option(runner, tag):
        worker, row = group.capture(api, runner, True, rust=True)
    row["rust_grid"] = grid
    row["rust_panels"] = [v.rust for v in worker._qsa.panels.values()]
    check.layout(row, tag)
    return worker, row


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(runner.attention.membership.__file__).with_name("device.ptx")
    d["attention_ptx"] = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(d["attention_ptx"] == check.ATTN, "Wrong short-QSA PTX")
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = capture(api, runner, tag)
        d["arms"][tag] = row
        print("captured", tag, len(row["rust_grid"]), flush=True)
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
        row = {}
        for name, pair in (("original", check.ORDER), ("control", check.CONTROL)):
            row[name] = group.isolated(
                api,
                runner,
                dict(zip(pair, workers.values(), strict=True)),
                length,
                order=pair,
                layout=check.positions,
                scope=lambda tag: option(runner, tag),
            )
        d["micro"].append(row)
        print(
            "isolated",
            length,
            [v["speedup"] for v in check.micro(row, length).values()],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
