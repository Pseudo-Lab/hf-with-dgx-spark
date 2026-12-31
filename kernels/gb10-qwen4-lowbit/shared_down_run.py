"""Match single-row GEMV arithmetic, then measure Triton and CUDA Rust at C32."""

import argparse
import hashlib
import re
import subprocess
import tempfile
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from cuda.bindings import driver as cu

import accuracy
import evidence as ev
import gate_round_check as gate
import gpuwerk32_run as replay
import predicated_run as experiment
import shared_down_check as check
import shared_down_edge as edge
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


def cubin(tool, path):
    text = path.read_text()
    header = text[: text.index(".address_size 64") + len(".address_size 64")]
    entries = re.findall(r"(?ms)^\.visible \.entry shared_down_d\d+\(.*?^}", text)
    ev.check(len(entries) == 5, "Expected five shared expert PTX entries")
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "shared.ptx"
        obj = src.with_suffix(".cubin")
        src.write_text(header + "\n" + "\n".join(entries) + "\n")
        subprocess.run([tool, "-arch=sm_121", src, "-o", obj], check=True)
        return obj.read_bytes()


def assemblers(mod, binding, toolchain, device):
    def ok(v):
        code, value = v
        ev.check(
            code == cu.CUresult.CUDA_SUCCESS, "Could not load the shared expert kernels"
        )
        return value

    path = Path(mod.__file__).with_name("device.ptx")
    ev.check(
        hashlib.sha256(path.read_bytes()).hexdigest() == check.AFTER, "Unexpected PTX"
    )
    x, (w,) = edge.values(device, 512, 1, (2048,))
    expected = edge.reference(x, [w])
    tables = {}
    ctx, _, launch = binding
    for k in gate.VERSIONS:
        chosen = binding
        digest = None
        if k != "driver":
            tool = (toolchain / k / "ptxas").resolve()
            digest = hashlib.sha256(tool.read_bytes()).hexdigest()
            ev.check(digest == gate.ASSEMBLERS[k], "Wrong ptxas binary")
            handle = ok(cu.cuModuleLoadData(cubin(tool, path)))
            chosen = (
                ctx,
                {
                    name: ok(cu.cuModuleGetFunction(handle, name.encode()))
                    for name in mod.NAMES
                },
                launch,
            )
        counts = []
        for n in range(1, 17):
            result = mod.project(chosen, x[:n], w)
            counts.append(edge.mismatches(result, expected[:n]))
        tables[k] = {"sha256": digest, "mismatches": counts}
        if k != "driver":
            (status,) = cu.cuModuleUnload(handle)
            ev.check(status == cu.CUresult.CUDA_SUCCESS, "Could not release cubin")
    check.devices(tables)
    return tables


def projection(runner, moe, binding):
    device = runner.device
    rng = torch.Generator(device=device).manual_seed(639)
    ws = [l.mlp.shared_expert.down_proj.weight for l in runner.text.layers]
    ev.check(len(ws) == 40, "Missing shared expert")
    x = torch.randn((40, 16, 512), device=device, dtype=torch.bfloat16, generator=rng)
    # Only the synthetic four-column fixture has a known integer oracle.
    # Evaluate all sixteen independent rows of each real matrix directly.
    expected = torch.stack(
        [
            torch.cat(
                [torch.nn.functional.linear(row, weight) for row in rows.split(1)]
            )
            for rows, weight in zip(x, ws, strict=True)
        ]
    )
    ev.check(
        torch.isfinite(expected).all() and expected.abs().max() > 0, "Empty reference"
    )
    graphs = {}
    hashes = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    results = {}
    for tag in check.ORDER:

        def batch(tag=tag):
            return torch.stack(
                [
                    moe.down(a, b)
                    if tag == "triton"
                    else moe.shared_down.project(binding, a, b)
                    for a, b in zip(x, ws, strict=True)
                ]
            )

        ev.check(
            edge.mismatches(batch(), expected) == 0, "Wrong projection during warmup"
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = batch()
        result.fill_(float("nan"))
        graph.replay()
        ev.check(
            edge.mismatches(result, expected) == 0, "Wrong projection after capture"
        )
        hashes[tag] = accuracy.checksum(result)
        results[tag] = result
        graphs[tag] = graph
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    trials = []
    for i in range(16):
        times = []
        for tag in check.ORDER[:: 1 if i % 2 == 0 else -1]:
            results[tag].fill_(float("nan"))
            a.record()
            graphs[tag].replay()
            b.record()
            b.synchronize()
            times.append([tag, round(a.elapsed_time(b) * 1e6)])
            ev.check(
                edge.mismatches(results[tag], expected) == 0,
                "Changed result during timing",
            )
        trials.append(times)
    return {
        "expected": accuracy.checksum(expected),
        "outputs": hashes,
        "trials": trials,
    }


def exercise(api, runner, d, samples, prompts, gold, *, folder, legacy):
    moe = import_module(api.__name__ + ".moe")
    mod = moe.shared_down
    binding = runner.gate_kv._owners[0][1].binding
    d["edge"] = {"legacy": ev.read(legacy), "current": edge.inspect()}
    d["compilers"] = assemblers(mod, binding, folder, runner.device)
    d["projection"] = projection(runner, moe, binding)
    print("shared", check.micro(d["projection"]), flush=True)
    workers = {}
    operation = mod.project

    def capture(tag):
        grid = []

        def choose(target, x, w):
            if torch.cuda.is_current_stream_capturing():
                grid.append([*x.shape, *w.shape])
            return moe.down(x, w) if tag == "triton" else operation(target, x, w)

        with patch.object(mod, "project", choose):
            worker, row = prep.capture(
                api,
                runner,
                wide.settings("p8-wide"),
                vector=True,
                tiles=True,
                record_routes=True,
                mixed=True,
            )
        check.layout(grid)
        row["shared_grid"] = grid
        return worker, row

    for tag in check.ORDER:
        workers[tag], d["arms"][tag] = capture(tag)
        print("graph", tag, len(d["arms"][tag]["shared_grid"]), flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for name in ("root", "private", "suite", "folder", "assemblers", "old"):
        p.add_argument(name, type=Path)
    p.set_defaults(git=True)
    a = p.parse_args()
    experiment.run(
        a,
        experiment=check,
        compare=partial(exercise, folder=a.assemblers, legacy=a.old),
    )
