"""Replay singleton W3 down jobs captured during a real eight-prompt prefill."""

import hashlib
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

import evidence as ev
import prefill_join_run as joined
import w3_single_check as study
from vocab_extent import digest


def record(api, runner, worker, wave):
    calls = []
    dispatch = api.front.packed_dispatch

    def watch(x, w, plan, y):
        if w.shape == (256, 2048, 512):
            offsets, jobs, sizes, _, _ = plan
            ev.check(sizes[0] > 0, "No singleton jobs")
            calls.append((x.clone(), w, offsets.clone(), jobs[0][: sizes[0]].clone()))
        return dispatch(x, w, plan, y)

    worker.set_prefill_group(8, projections="chunk")
    packed = import_module(api.__name__ + ".prefill_group")
    with patch.object(api.front, "packed_dispatch", watch):
        packed.packed(runner, wave[:8], projections=worker._prompt_projections)
    ev.check(len(calls) == 40, "Wrong number of captured down projections")
    return calls


def launch(api, binding, row, y, kind):
    x, w, offs, jobs = row
    n = jobs.numel()
    if kind == "triton":
        bits, group = api.kernels._format(w)
        api.kernels._single[(512, n)](
            x,
            *api.kernels._args(w),
            offs,
            jobs,
            y,
            2048,
            512,
            bits,
            group,
            4,
            num_warps=1,
            num_stages=1,
        )
    else:
        ev.check(kind == "rust", "Unknown method")
        api.front._launch(
            binding[1]["w3_one_down"],
            32,
            128,
            x,
            w.low,
            w.high,
            w.scale,
            w.column,
            w.bias,
            offs,
            jobs,
            y,
            rows=n,
        )


def inspect(api, binding, row, buffer):
    # Keep all offsets for the measured job. For the independent control,
    # restore each expert once and feed only singleton rows to grouped_mm.
    x, w, offsets, labels = row
    sorted_jobs = labels.long().sort().values
    ev.check(
        sorted_jobs.min().item() >= 256
        and sorted_jobs.max().item() < 9 * 256
        and sorted_jobs.unique().numel() == labels.numel(),
        "Wrong private expert slots",
    )
    ends = offsets[sorted_jobs].long()
    ev.check(
        torch.equal(ends - offsets[sorted_jobs - 1], torch.ones_like(ends)),
        "Wrong expert count",
    )
    active = ends - 1
    targets = x[active]
    dense = import_module(api.__name__ + ".tc_matrix").reference(w)
    next_row = 0
    parts = []
    for owner in range(1, 9):
        ids = sorted_jobs[sorted_jobs // 256 == owner] % 256
        if ids.numel():
            last_row = next_row + ids.numel()
            offs = torch.bincount(ids, minlength=256).cumsum(0, dtype=torch.int32)
            parts.append(
                torch.nn.functional.grouped_mm(
                    targets[next_row:last_row], dense.transpose(1, 2), offs=offs
                )
            )
            next_row = last_row
    gold = torch.cat(parts)
    valid = torch.zeros(x.size(0), device=x.device, dtype=torch.bool)
    valid[active] = True
    entry = {
        "jobs": labels.numel(),
        "active": int(torch.unique(sorted_jobs % 256).numel()),
        "input": digest(targets),
        "slots": digest(labels),
        "reference": digest(gold),
    }
    for kind in study.KINDS:
        buffer.fill_(float("nan"))
        launch(api, binding, row, buffer, kind)
        result = buffer[active]
        ev.check(
            torch.isfinite(result).all()
            and buffer[~valid].isnan().all()
            and torch.equal(result.view(torch.int16), gold.view(torch.int16)),
            "Changed singleton words or unexpected store",
        )
        entry[kind] = digest(result)
    return entry


def micro(api, runner, worker, waves):
    path = Path(api.front.__file__).with_name("device.ptx")
    ev.check(
        hashlib.sha256(path.read_bytes()).hexdigest() == study.LOWBIT, "Changed PTX"
    )
    rows = record(api, runner, worker, waves[0])
    buffer = rows[0][0].new_empty((rows[0][0].size(0), 2048))
    layers = [inspect(api, runner.front, row, buffer) for row in rows]

    def run(name):
        for row in rows:
            launch(api, runner.front, row, buffer, name)

    for name in study.KINDS:
        run(name)
    torch.cuda.synchronize()
    times = []
    for name in study.MICRO:
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(3):
            run(name)
        stop.record()
        stop.synchronize()
        times.append([name, start.elapsed_time(stop) / 3])
    return {"ptx": study.LOWBIT, "layers": layers, "times": times}


if __name__ == "__main__":
    joined.main(study, capture=micro)
