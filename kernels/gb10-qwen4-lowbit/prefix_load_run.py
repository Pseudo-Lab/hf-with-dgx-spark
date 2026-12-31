"""Compare Rust prefix loads to explicit truncation, using the same input buffers."""

import argparse
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import kernels
import torch

import accuracy
import evidence as ev
import prefix_load_check as check
import progressive_fit as fit
import progressive_run as panel
import record as r
import retrieval_check
import study


def compare(mod, stream, levels, bits, x, ids):
    def explicit():
        return mod.prepare(stream[..., : 4 * bits].contiguous(), levels, bits)

    def direct():
        return mod.load_prefix(stream, levels, bits)

    controls = {"A": explicit, "B": direct}
    wanted = explicit()
    got = direct()
    target = wanted.project(x, ids)
    output = got.project(x, ids)
    ev.check(
        torch.equal(got.table, wanted.table)
        and torch.equal(got.low, wanted.low)
        and torch.equal(output.view(torch.int16), target.view(torch.int16)),
        "Changed prefix weights or projection",
    )
    row = {
        "bytes": got.low.nbytes,
        "book": got.table.nbytes,
        "order": check.ORDER,
        "runs": [],
        "low": accuracy.checksum(got.low),
        "expected": accuracy.checksum(wanted.low),
        "control": accuracy.checksum(target),
        "output": accuracy.checksum(output),
    }
    del wanted, got, target, output
    for arm in check.ORDER:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        weight = controls[arm]()
        torch.cuda.synchronize()
        elapsed = perf_counter_ns() - start
        row["runs"].append([elapsed, torch.cuda.max_memory_allocated() - before])
        study.equal(
            accuracy.checksum(weight.low), row["expected"], "Changed timed preparation"
        )
        del weight
    return row


def trial(mod, root, name, shape, levels, lut):
    data = panel.load(root, name, *shape)
    raw = mod.encode(data, lut)
    out = {
        "input": accuracy.checksum(data),
        "packed": accuracy.checksum(raw),
        "widths": {},
    }
    del data
    _, k = shape
    ids = torch.arange(64, device="cuda").view(8, 8)
    x = torch.randn((8 if k == 2048 else 64, k), device="cuda", dtype=torch.bfloat16)
    for bits, level in enumerate(levels, 2):
        row = compare(mod, raw, level, bits, x, ids)
        out["widths"][str(bits)] = row
        print(
            name, bits, check.stats(row, check.base.N * shape[0] * k, bits), flush=True
        )
    wide = mod.load_prefix(raw, levels[1], 3)
    narrow = mod.share_two(wide, levels[0])
    out["shared"] = (
        wide.low.data_ptr() == narrow.low.data_ptr()
        and accuracy.checksum(narrow.low) == out["widths"]["2"]["low"]
    )
    del wide
    out["shared_output"] = accuracy.checksum(narrow.project(x, ids))
    return out


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh output directory")
    r.setup()
    source = ev.read(a.inputs / "progressive/fit.json")
    fit.audit(source)
    original = ev.read(a.inputs / "progressive-gpu/result.json")
    check.base.audit(original, a.inputs, True)
    d = r.environment([retrieval_check.source(f) for f in sorted(check.SOURCES)])
    d.update(
        previous=original["verified"],
        layer=check.base.LAYER,
        experts=[128, 256],
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        panels={},
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = import_module(api.__name__ + ".progressive")
    tables = source["modes"]["joint"]["books"]
    levels = tuple(
        torch.tensor(tables[str(b)], dtype=torch.int16, device="cuda").view(
            torch.bfloat16
        )
        for b in range(2, 5)
    )
    lut = mod.dictionary(levels)
    for name, shape in check.base.SHAPES.items():
        d["panels"][name] = trial(mod, a.root, name, shape, levels, lut)
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(d, a.inputs, True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "inputs", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
