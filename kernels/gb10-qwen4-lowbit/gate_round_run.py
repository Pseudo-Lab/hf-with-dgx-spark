"""Check GB10 projection underflow, isolate changed PTX, and measure Qwen 4."""

import argparse
import contextlib
import hashlib
import itertools
import re
import subprocess
import tempfile
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from cuda.bindings import driver as cu

import evidence as ev
import gate_round_check as check
import gpuwerk32_run as replay
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide32
import vocab32_run as model_run


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assembled(tool, source):
    text = source.decode("ascii")
    parts = re.findall(r"(?ms)^\.visible \.entry gate_kv_d\d+\(.*?^}", text)
    ev.check(len(parts) == len(check.WIDTHS), "Expected nine PTX entries")
    header = text[: text.index(".address_size 64") + len(".address_size 64")]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "gates.ptx"
        exe = p.with_suffix(".cubin")
        p.write_text(header + "\n" + "\n".join(parts) + "\n")
        subprocess.run([tool, "-arch=sm_121", p, "-o", exe], check=True)
        return exe.read_bytes()


def bindings(ops, runner, d, folder):
    def unwrap(r):
        rc, out = r
        ev.check(rc == cu.CUresult.CUDA_SUCCESS, "Loading gate projections failed")
        return out

    mod = []

    def load(src):
        handle = unwrap(cu.cuModuleLoadData(src))
        mod.append(handle)
        return (
            ctx,
            {k: unwrap(cu.cuModuleGetFunction(handle, k.encode())) for k in ops.NAMES},
            launch,
        )

    path = Path(ops.__file__).with_name("device.ptx")
    d["predecessor"] = check.PREVIOUS
    d["ptx"] = {"previous": check.BEFORE, "fma": digest(path)}
    ev.check(d["ptx"]["fma"] == check.TUNED, "Wrong fused PTX")
    previous = check.base.ptx(check.PREVIOUS, check.BEFORE)
    tables = [w for _, w in runner.gate_kv._owners]
    current = tables[0].binding
    ctx, _, launch = current
    ev.check(
        len(tables) == 50 and all(w.binding is current for w in tables),
        "Different tables",
    )
    data = {"driver": {"previous": load(previous + b"\0"), "fma": current}}
    d["assemblers"] = {}
    for v, expected in check.ASSEMBLERS.items():
        tool = (folder / v / "ptxas").resolve()
        d["assemblers"][v] = digest(tool)
        ev.check(d["assemblers"][v] == expected, "Different ptxas build")
        data[v] = {
            "previous": load(assembled(tool, previous)),
            "fma": load(assembled(tool, path.read_bytes())),
        }
    return tables, data, mod


def edge(ops, collection, device):
    traces = {v: {tag: [] for tag in check.ORDER} for v in collection}
    raw = check.values(True)
    vals = list(itertools.permutations([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)]))
    for n in check.SIZES:
        w = torch.zeros((n, 2048), dtype=torch.bfloat16, device=device)
        x = w.new_zeros(16, 2048)
        columns = torch.arange(0, 128, 32, device=device)
        x[:, columns] = w.new_tensor(
            [2.0**-133, -(2.0**-133), 2.0**-132, -(2.0**-132)] * 4
        ).unsqueeze(1)
        w[:, columns] = w.new_tensor(vals).repeat((n + 23) // 24, 1)[:n]
        oracle = w.new_tensor(raw, dtype=torch.int16).repeat(4, (n + 23) // 24)[:, :n]
        pieces = w.split((512, 512, n - 1024))
        ref = torch.cat(
            [torch.cat([F.linear(row, p) for p in pieces], dim=1) for row in x.split(1)]
        )
        ev.check(
            torch.equal(oracle, ref.view(torch.int16)),
            "Hardware reference disagrees with integer arithmetic",
        )
        weights = ops.Rows(w, collection["driver"]["fma"])
        for v, inputs in collection.items():
            for tag, binding in inputs.items():
                weights.binding = binding
                counts = []
                for size in check.WIDTHS:
                    z = torch.cat(weights.project(x[:size], None), dim=1)
                    counts.append(int((z.view(torch.int16) != oracle[:size]).sum()))
                traces[v][tag].append(counts)
    check.edge_audit(traces)
    return traces


@contextlib.contextmanager
def select(ops, weights, driver, tag, grid=None):
    context, functions, launch = driver[tag]
    names = {id(functions[k]): int(k.rsplit("d", 1)[1]) for k in ops.NAMES}

    def record(fn, blocks, threads, *args):
        if torch.cuda.is_current_stream_capturing():
            grid.append([names[id(fn)], blocks, threads])
        return launch(fn, blocks, threads, *args)

    table = {d: 4 for d in check.WIDTHS} if tag == "previous" else ops.WARPS
    binding = (context, functions, launch if grid is None else record)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(ops, "WARPS", table))
        for w in weights:
            stack.enter_context(patch.object(w, "binding", binding))
        yield


def measure(ops, weights, driver, device, table, n):
    # All 40 shared MLP and 10 indexed attention tables, one pass each.
    gen = torch.Generator(device=device).manual_seed(620 + n)
    batch = [
        (
            w,
            torch.randn((n, 2048), device=device, dtype=torch.bfloat16, generator=gen),
            table if w.tail == 256 else None,
        )
        for w in weights
    ]

    def run():
        return [w.project(x, a) for w, x, a in batch]

    graphs = {}
    captured = {}
    stream = torch.cuda.Stream()
    expected = None
    for tag in check.ORDER:
        with select(ops, weights, driver, tag):
            actual = run()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = run()
            graphs[tag] = g
            captured[tag] = out
            g.replay()
            if expected is None:
                expected = actual
            for a, b, c in zip(expected, actual, out, strict=True):
                for x, y, z in zip(a, b, c, strict=True):
                    ev.check(
                        all(
                            torch.equal(x.view(torch.int16), q.view(torch.int16))
                            for q in (y, z)
                        ),
                        "Graph or projection changed",
                    )
            for _ in range(3):
                g.replay()
    results = []
    for i in range(16):
        trials = []
        for tag in check.ORDER if i % 2 == 0 else check.ORDER[::-1]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            graphs[tag].replay()
            b.record()
            trials.append((tag, a, b))
        torch.cuda.synchronize()
        results.append([[k, round(a.elapsed_time(b) * 1e6)] for k, a, b in trials])
    return results


def exercise(api, runner, d, samples, prompts, gold, *, folder):
    ops = import_module(api.__name__ + ".gate_kv")
    weights, handles, modules = bindings(ops, runner, d, folder)
    device = weights[0].low.device
    d["edge"] = edge(ops, handles, device)
    print("subnormal", check.edge_audit(d["edge"]), flush=True)
    driver = handles["driver"]
    d["micro"] = {
        str(n): measure(ops, weights, driver, device, runner.tables[0], n)
        for n in (1, 8, 16)
    }
    print(
        "projection",
        [(k, v["speedup"]) for k, v in check.micro(d["micro"]).items()],
        flush=True,
    )
    workers = {}
    for tag in check.ORDER:
        grid = []
        with select(ops, weights, driver, tag, grid):
            workers[tag], row = model_run.capture(
                api,
                runner,
                wide32.settings("p8-wide"),
                vector=True,
                tiles=True,
                record_routes=True,
            )
        row["gate_grid"] = grid
        print("graph", tag, len(grid), grid[:3], flush=True)
        check.launches(tag, grid, tuned=True)
        d["arms"][tag] = row
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        model_run.clean(worker)
        wide32.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)
    del workers, modules


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder", "assemblers"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    args = p.parse_args()
    experiment.run(
        args, experiment=check, compare=partial(exercise, folder=args.assemblers)
    )
