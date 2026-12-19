"""Exercise native and Triton one-row Qwen4 projections without any model files.

Run the same script in two fresh processes, selecting each implementation
via PYTHONPATH. Only the measured package changes. Sources must be clean.
"""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from cuda.bindings import driver as cu
from gb10_qwen4_lowbit import (
    checks,
    exponent,
    front,
    kernels,
    lossless,
    microscale,
    tc_matrix,
    trellis,
    w3,
)

import evidence as ev
import gate_round_check as gate
import singleton_round_check as study


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(x):
    return sha(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())


def cuda(pair):
    status, value = pair
    ev.check(status == cu.CUresult.CUDA_SUCCESS, "Could not load comparison kernel")
    return value


def extract(src, names):
    # Assemble only the entries tested below. Each uses inline PTX and
    # static block-local shared memory, with no module-level dependency.
    txt = src.decode("ascii")
    entries = re.findall(
        r"(?ms)^\.visible \.entry ((?:w3|p4|mixed|exp|zip|vzip)_one_(?:up|down))(\(.*?^})",
        txt,
    )
    ev.check(
        {k for k, _ in entries} == names and len(entries) == len(names),
        "Unexpected PTX symbols",
    )
    header = txt[: txt.index(".address_size 64") + len(".address_size 64")]
    return (
        header + "\n" + "\n".join(".visible .entry " + k + v for k, v in entries) + "\n"
    )


@contextmanager
def compilers(before, binding, path, tools):
    names = study.symbols(before)
    modules = []
    result = {"driver": {k: binding[1][k] for k in names}}
    source = extract(path.read_bytes(), names)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ptx = Path(tmp) / "singletons.ptx"
            binary = ptx.with_suffix(".cubin")
            ptx.write_text(source)
            for version, expected in gate.ASSEMBLERS.items():
                tool = tools / version / "ptxas"
                ev.check(sha(tool.read_bytes()) == expected, "Different ptxas version")
                subprocess.run([tool, "-arch=sm_121", ptx, "-o", binary], check=True)
                mod = cuda(cu.cuModuleLoadData(binary.read_bytes()))
                modules.append(mod)
                result[version] = {
                    k: cuda(cu.cuModuleGetFunction(mod, k.encode("ascii")))
                    for k in names
                }
        yield result
    finally:
        torch.cuda.synchronize()
        for mod in modules:
            ev.check(
                cu.cuModuleUnload(mod)[0] == cu.CUresult.CUDA_SUCCESS, "Unload failed"
            )


def witness(dev, m, k):
    # Four scales/signs and all 24 permutations. Shift the starting
    # lane and panel independently of each expert's output coordinate.
    n = 96
    stride = 16 if k == 2048 else 1
    x = torch.zeros((n, k), dtype=torch.bfloat16, device=dev)
    col = torch.full_like(x, 2.0**-6)
    values = list(itertools.permutations((2.0**-16, 2.0**-17, 0.5, -(2.0**-16))))
    for i, (s, p) in enumerate(itertools.product((1, -1, 2, -2), values)):
        base = i % 16 + (i * 7 % 32) * 64 if k == 2048 else (i * 7 % 128) * 4
        sl = slice(base, base + stride * 4, stride)
        a = x.new_tensor(p)
        x[i, sl] = a.sign() * (s * 2.0**-133)
        col[i, sl] = a.abs()
    bank = trellis.Expert((n, m, k), 3, 128, dev, cyclic=True)
    bank.low.zero_()
    bank.high.zero_()
    bank.scale.fill_(1)
    bank.column.copy_(col)
    bank.bias = torch.ones_like(bank.bias)
    w3.transform(bank)
    raw = col[:, None, :].expand(n, m, k).contiguous()
    ev.check(
        torch.equal(tc_matrix.reference(bank).view(torch.int16), raw.view(torch.int16)),
        "W3 did not reproduce the operands",
    )
    yield "tie", raw, bank, [x]


def random_cases(dev, m, k):
    gen = torch.Generator(device=dev).manual_seed(67876 + k)
    n = 8

    def random(*shape):
        return torch.randn(*shape, device=dev, generator=gen)

    xs = [(random(n, k) * 2.0**scale).bfloat16() for scale in study.POWERS]
    raw = (random(n, m, k) * 0.025).bfloat16()
    yield "raw", raw, None, xs
    bank = trellis.Expert((n, m, k), 3, 128, dev, cyclic=True)
    for part in (bank.low, bank.high):
        part.random_(-32768, 32768, generator=gen)
    bank.scale.uniform_(-0.1, 0.1, generator=gen)
    bank.column.uniform_(0.25, 1.5, generator=gen)
    w3.transform(bank)
    yield "w3", tc_matrix.reference(bank), bank, xs
    four = microscale.Expert((n, m, k), dev)
    four.low.random_(-(1 << 31), 1 << 31, generator=gen)
    four.fragment_words = True
    yield "p4", four.reference(), four, xs


def readout(y, ref, tie):
    ev.check(
        y.shape == ref.shape and y.dtype == ref.dtype == torch.bfloat16, "Wrong output"
    )
    words = y.view(torch.int16)
    ev.check(torch.isfinite(y).all().item(), "Nonfinite or missing store")
    if tie:
        ev.check(
            torch.equal(words, words[:, 0:1].expand_as(words)), "Nonuniform columns"
        )
        return words[:, 0].tolist()
    return [int((words != ref.view(torch.int16)).sum()), digest(y)]


def rust_inputs(name, raw, bank, binding):
    n, _, k = raw.shape
    side = "up" if k == 2048 else "down"
    dev = raw.device
    out = {}
    if name in ("tie", "raw"):
        for prefix, paired, vector in (
            ("exp", False, False),
            ("zip", True, False),
            ("vzip", True, True),
        ):
            obj = exponent.Exponents(raw, binding, paired=paired, vectorized=vector)
            out[prefix] = (8, (obj.low, obj.high, obj.literals), None)
    if bank is not None:
        table = microscale.tables(dev)[1]
        lookup = torch.arange(256, device=dev, dtype=torch.int32)
        # Only [0,n) gets a job. Unused branch arguments are valid
        # aligned buffers, never accessed by this launch.
        if name == "p4":
            args = (bank.low,) * 4 + (table,)
            if side == "up":
                out["p4"] = (2, args, None)
            mix = (*args, bank.low, table, ~lookup)
            count = 256 - n
        else:
            args = (bank.low, bank.high, bank.scale, bank.column, bank.bias)
            if f"w3_one_{side}" in binding[1]:
                out["w3"] = (2 if side == "up" else 4, args, None)
            mix = (*args, bank.low, table, lookup)
            count = n
        out["mixed"] = (4, mix, count << 2)
    return out


def run_one(name, raw, bank, xs, binding, functions):
    n, m, k = raw.shape
    dev = raw.device
    side = "up" if k == 2048 else "down"
    _, plan = kernels.schedule(torch.arange(n, device=dev))
    offs, jobs = plan[0][:n], plan[1][0][:n]
    ev.check(plan[2][0] == n, "Expected only one-row jobs")
    args = rust_inputs(name, raw, bank, binding)
    variants = {"raw": raw}
    if name in ("raw", "tie"):
        variants["lossless"] = lossless.encode(raw)
    if bank is not None:
        variants["packed"] = bank
    tie = name == "tie"
    data = {"weights": digest(raw), "cases": []}
    for x in xs:
        ref = F.grouped_mm(x, raw.transpose(1, 2), offs=offs)
        row = {
            "x": digest(x),
            "reference": readout(ref, ref, tie),
            "triton": {},
            "rust": {},
        }
        for label, w in variants.items():
            actual = kernels.grouped(x, w, plan)
            row["triton"][label] = readout(actual, ref, tie)
        for version, ops in functions.items():
            values = {}
            for prefix, (warps, operands, control) in args.items():
                y = torch.full_like(ref, float("nan"))
                key = f"{prefix}_one_{side}"
                front._launch(
                    ops[key],
                    m // (16 * warps),
                    32 * warps,
                    x,
                    *operands,
                    offs,
                    jobs,
                    y,
                    rows=n,
                    control=control,
                )
                values[prefix] = readout(y, ref, tie)
            row["rust"][version] = values
        data["cases"].append(row)
    return data


@torch.inference_mode()
def measure(tools):
    path = Path(front.__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True).strip()

    ref = git("rev-parse", "HEAD")
    ev.check(
        ref in study.COMMITS and not git("status", "--porcelain"),
        "Use a pinned clean checkout",
    )
    ptx = path / "device.ptx"
    sources = {k: sha((path / k).read_bytes()) for k in study.FILES}
    ev.check(sources["device.ptx"] == study.COMMITS[ref], "Wrong PTX")
    dev = torch.device("cuda", torch.cuda.current_device())
    ev.check(checks.supported(dev), "Pinned GB10 environment required")
    binding = front.qualify(dev)
    ev.check(binding is not None, "Preflight failed")
    d = {
        "commit": ref,
        "sources": sources,
        "assemblers": gate.ASSEMBLERS,
        "measurements": {},
    }
    with compilers(ref == study.PREVIOUS, binding, ptx, tools) as funcs:
        for m, k in study.SHAPES:
            cases = itertools.chain(witness(dev, m, k), random_cases(dev, m, k))
            for name, raw, bank, xs in cases:
                label = f"{k}_{name}"
                d["measurements"][label] = run_one(name, raw, bank, xs, binding, funcs)
                print(label, len(xs), flush=True)
    d["verified"] = ev.fingerprint(d)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tools", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    value = measure(a.tools)
    with a.output.open("x") as f:
        json.dump(value, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
