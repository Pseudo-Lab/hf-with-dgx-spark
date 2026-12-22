"""Unmodified releases and current code receive identical BF16 projection inputs."""

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace as Box

import torch

import gate_round_check as oracle

WIDTHS = (1, 2, 4, 8, 16)
SHAPES = {
    "shared": (512, 1, (2048,)),
    "keys": (2048, 16, (8192, 2048)),
    "delta": (2048, 32, (32, 32)),
    "index": (2048, 32, (512, 512, 640)),
}


def values(device, k, stride, widths):
    x = torch.zeros((16, k), dtype=torch.bfloat16, device=device)
    cols = [i * stride for i in range(4)]
    x[:, cols] = x.new_tensor([2**-133, -(2**-133), 2**-132, -(2**-132)] * 4)[:, None]
    mats = []
    for m in widths:
        w = x.new_zeros((m, k))
        terms = x.new_tensor(
            list(itertools.permutations((2**-16, 2**-17, 0.5, -(2**-16))))
        )
        w[:, cols] = terms.repeat((m + 23) // 24, 1)[:m]
        mats.append(w)
    return x, mats


def mismatches(y, t):
    if not (y.shape == t.shape and y.dtype == t.dtype == torch.bfloat16):
        raise ValueError("Wrong projection output shape or dtype")
    return int((y.view(torch.int16) != t.view(torch.int16)).sum())


def reference(x, mats):
    ref = torch.cat(
        [
            torch.cat([torch.nn.functional.linear(y, w) for y in x.split(1)])
            for w in mats
        ],
        1,
    )
    terms = torch.tensor(oracle.values(True), dtype=torch.int16, device=x.device)
    bits = torch.cat(
        [terms.repeat(4, (len(w) + 23) // 24)[:, : len(w)] for w in mats], 1
    )
    if mismatches(ref, bits.view(torch.bfloat16)):
        raise RuntimeError("The integer oracle does not match single-row linear")
    return ref


def apply(name, x, mats):
    from gb10_qwen4_lowbit import lexical, moe, small

    n = x.size(0)
    if name == "shared":
        return moe.down(x, mats[0])
    if name == "keys":
        return lexical.projections(x, *mats).view(n, -1)
    if name == "delta":
        op = Box(in_proj_a=Box(weight=mats[0]), in_proj_b=Box(weight=mats[1]))
        return small.coefficients(op, x).view(n, -1)
    if name == "index":
        op = Box(
            k_proj=Box(weight=mats[0]),
            v_proj=Box(weight=mats[1]),
            indexer=Box(index_qk_proj=Box(weight=mats[2])),
        )
        return torch.cat(moe.projections(op, x, ranked=True), dim=1)
    raise ValueError(name)


@torch.inference_mode()
def inspect():
    from gb10_qwen4_lowbit import delta, lexical, moe, small

    sources = {}
    for mod in (delta, lexical, moe, small):
        path = Path(mod.__file__).resolve()
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    root = path.parents[2]
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dev = torch.device("cuda", torch.cuda.current_device())
    measured = {}
    for name, (k, stride, widths) in SHAPES.items():
        x, mats = values(dev, k, stride, widths)
        ref = reference(x, mats)
        data = {}
        for n in WIDTHS:
            y = apply(name, x[:n], mats)
            data[str(n)] = mismatches(y, ref[:n])
        measured[name] = data
        if name == "delta":
            rows = delta.Rows(*mats, delta.qualify(dev))
            measured["rust_delta"] = {
                str(n): mismatches(rows.project(x[:n]).view(n, -1), ref[:n])
                for n in WIDTHS
            }
    return {"commit": rev, "sources": sources, "counts": measured}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = parser.parse_args().output
    with result.open("x") as f:
        json.dump(inspect(), f, sort_keys=True)
