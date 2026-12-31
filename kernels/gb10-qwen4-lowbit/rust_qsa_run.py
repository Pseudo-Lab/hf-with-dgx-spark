"""Compare CUDA Rust and Triton within the same 32-row QSA graph."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch

import evidence as ev
import gpuwerk32_run as replay
import group_qsa_run as group
import predicated_run as experiment
import rust_qsa_check as check
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


def capture(api, runner, rust, *, pack_exponents=False):
    m = runner.attention.membership
    launch = m._launch
    grid = []
    f = m._loaded(runner.device)
    names = {int(f[x]): x for x, *_ in check.GRID}

    def observe(fn, blocks, threads, *tensors, rows=1, planes=1, control=None):
        if int(fn) in names and torch.cuda.is_current_stream_capturing():
            grid.append([names[int(fn)], blocks, rows, planes, threads, len(tensors)])
        return launch(
            fn, blocks, threads, *tensors, rows=rows, planes=planes, control=control
        )

    with patch.object(m, "_launch", observe):
        worker, row = group.capture(
            api, runner, True, rust=rust, pack_exponents=pack_exponents
        )
    row["rust_grid"] = grid
    row["rust_panels"] = [v.rust for v in worker._qsa.panels.values()]
    check.layout(row, rust)
    return worker, row


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(runner.attention.membership.__file__).with_name("device.ptx")
    d["attention_ptx"] = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(d["attention_ptx"] == check.ATTN, "Wrong short-QSA PTX")
    workers = {}
    for tag in check.ORDER:
        workers[tag], row = capture(api, runner, tag == "rust")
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
        row = group.isolated(api, runner, workers, length, order=check.ORDER)
        d["micro"].append(row)
        print("isolated", length, check.micro(row, length), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
