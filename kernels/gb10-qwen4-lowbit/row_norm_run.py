"""C32 end-to-end and isolated residual/RMSNorm comparisons using Qwen 4 on GB10."""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import accuracy
import evidence as ev
import gpuwerk32_run as replay
import predicated_run as experiment
import row_norm_check as check
import state_vector_run as state
import torch
import vocab32_check as wide
import vocab32_run as prep


def capture(
    api, runner, enabled, *, pack_exponents=False, group_qsa=False, rust_group_qsa=False
):
    context, handles, run = runner.front
    ids = {
        id(h): k
        for k, h in handles.items()
        if k == "residual_decode" or k.startswith("ple_independent_")
    }
    grids = {"ple": [], "residual": []}

    def observe(fn, blocks, threads, *tensors, rows=1, control=None):
        name = ids.get(id(fn))
        if name and torch.cuda.is_current_stream_capturing():
            kind = "ple" if name.startswith("ple_") else "residual"
            grids[kind].append([name, blocks, rows, threads, len(tensors)])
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
            group_ple=True,
            row_norm=enabled,
            pack_exponents=pack_exponents,
            group_qsa=group_qsa,
            rust_group_qsa=rust_group_qsa,
        )
    row.update(grids)
    check.layout(row, enabled)
    return worker, row


def isolated(api, runner, width):
    m = import_module(api.__name__ + ".row_norm")
    small = import_module(api.__name__ + ".small")
    op = runner.text.layers[1].mlp_hyper_connection
    w = op.hc_norm.weight
    gen = torch.Generator(device=runner.device).manual_seed(642)

    def sample(d):
        return torch.randn(
            (width, 1, d), device=runner.device, dtype=torch.bfloat16, generator=gen
        ).split(8)

    def case():
        # The attention result is a list of distinct tensors, unlike
        # the factors and the previous layer's concatenated residual.
        return sample(8192), tuple(t.clone() for t in sample(2048)), sample(4)

    sources = [case() for _ in range(16)]

    def plain(xs, ys, fs):
        joined = torch.cat([small.join(*p) for p in zip(xs, ys, fs, strict=True)])
        norm = torch.empty_like(joined)
        runner.attention.norm._rms[(4 * width,)](
            joined,
            w,
            norm,
            2048,
            128,
            1,
            2048,
            2048,
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return joined.split(8), norm

    def fused(xs, ys, fs):
        return m.project(runner.front, op, xs, ys, fs)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs = {}
        outputs = {}
        for tag, fn in zip(check.ORDER, (plain, fused), strict=True):
            fn(*sources[0])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                outputs[tag] = [fn(*src) for src in sources]
            g.replay()
            graphs[tag] = g
        proof = []
        for left, right in zip(*outputs.values(), strict=True):
            pair = []
            for a, b in [
                (torch.cat(left[0]), torch.cat(right[0])),
                (left[1], right[1]),
            ]:
                ev.check(
                    torch.equal(a.view(torch.int16), b.view(torch.int16)),
                    "Changed residual or normalized input",
                )
                pair.append([accuracy.checksum(a), accuracy.checksum(b)])
            proof.append(pair)
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        trials = []
        for i in range(16):
            times = []
            for tag in check.ORDER[:: 1 if i % 2 == 0 else -1]:
                a.record()
                for _ in range(3):
                    graphs[tag].replay()
                b.record()
                b.synchronize()
                times.append([tag, round(a.elapsed_time(b) * 1e6)])
            trials.append(times)
    return {"calls": 48, "shape": [width, 1, 8192], "proof": proof, "trials": trials}


def exercise(api, runner, d, samples, prompts, gold):
    workers = {}
    for tag in check.ORDER:
        workers[tag], d["arms"][tag] = capture(api, runner, tag == "fused")
        print("captured", tag, len(d["arms"][tag]["residual"]), flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)
    d["micro"] = {}
    for width in (32, 128):
        result = isolated(api, runner, width)
        print("isolated", width, check.micro(result, width), flush=True)
        d["micro"][str(width)] = result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
