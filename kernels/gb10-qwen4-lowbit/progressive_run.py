"""Check a learned multi-precision stream on held-out rows and large expert matrices."""

import argparse
import json
import struct
import tempfile
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import kernels
import torch

import accuracy
import evidence as ev
import p4_fit
import progressive_check as check
import progressive_fit as fit
import record as r
import retrieval_check
import study


def held(root, mod, levels, lut):
    # The independent CPU fit used the same rows. Reconstitute those
    # exact bytes without opening any CUDA-visible file mapping.
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / name for name in ("train", "held")]
        p4_fit.sample(root, paths)
        ev.check(
            [fit.digest(p) for p in paths] == p4_fit.INPUTS,
            "Different validation weights",
        )
        raw = torch.frombuffer(bytearray(paths[1].read_bytes()), dtype=torch.bfloat16)
    stream = mod.encode(raw.view(4, 800, 2048).cuda(), lut).reshape(-1, 16)
    report = {}
    for width, book in enumerate(levels, 2):
        prefix = stream[:, : 4 * width].contiguous()
        aligned = torch.nn.functional.pad(
            prefix, (0, 0, 0, 4 * 1024 * 64 - len(prefix))
        )
        restored = mod.reference(aligned.view(4, 1024, 64, 4 * width), book, width)
        report[str(width)] = [
            prefix.nbytes,
            accuracy.checksum(prefix),
            accuracy.checksum(restored.flatten()[: fit.COUNT]),
        ]
    return report


def load(root, name, m, k):
    # Contiguous final 128 experts of one complete gate/up or down matrix.
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    key = f"model.language_model.layers.{check.LAYER}.mlp.experts.{name}"
    filename = index[key]
    ev.check(
        filename == Path(filename).name and filename.endswith(".safetensors"),
        "Expected a local shard",
    )
    cpu = torch.empty(check.N, m, k, dtype=torch.bfloat16)
    with (root / filename).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        ev.check(0 < n < 16 * 1024**2, "Invalid header size")
        meta = json.loads(f.read(n))[key]
        lo, hi = meta["data_offsets"]
        ev.check(
            meta["shape"] == [256, m, k]
            and meta["dtype"] == "BF16"
            and hi - lo == 2 * cpu.nbytes
            and lo >= 0,
            "Projection dimensions changed",
        )
        f.seek(8 + n + lo + cpu.nbytes)
        ev.check(
            f.readinto(memoryview(cpu.view(torch.uint8).numpy()).cast("B"))
            == cpu.nbytes,
            "Short read",
        )
    return cpu.cuda()


def capture(op, batches):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for x, ids in batches:
            op.project(x, ids)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    flag = import_module(type(op).__module__).checks._CAPTURING
    mark = flag.set(True)
    try:
        with torch.cuda.graph(graph, stream=side):
            output = [op.project(x, ids) for x, ids in batches]
    finally:
        flag.reset(mark)
    return graph, output


def test_outputs(output, ref):
    value = torch.cat(output)
    ev.check(
        torch.equal(value.view(torch.int16), ref.view(torch.int16)),
        "A routed output bit changed",
    )
    return accuracy.checksum(value)


def measure(d, base, candidate, reference):
    _, m, k = candidate.shape
    generator = torch.Generator(device="cuda").manual_seed(73012 + d + k)
    x = torch.randn(
        (check.N // 8 if k == 2048 else check.N, k),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    ids = torch.randperm(check.N, device="cuda", generator=generator).view(-1, 8)
    vec = x.repeat_interleave(8, 0) if k == 2048 else x
    gold = torch.cat(
        [
            torch.bmm(reference[row], values[:, :, None]).squeeze(-1)
            for row, values in zip(ids, vec.split(8), strict=True)
        ]
    )
    batches = list(zip(x.split(d if k == 2048 else d * 8), ids.split(d), strict=True))
    arms = {key: capture(op, batches) for key, op in (("A", base), ("B", candidate))}
    for graph, output in arms.values():
        graph.replay()
        test_outputs(output, gold)
        for dst in output:
            dst.view(torch.int16).fill_(-1)
        for _ in range(5):
            graph.replay()
        test_outputs(output, gold)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for tag in check.ORDER:
        graph, _ = arms[tag]
        start.record()
        for _ in range(check.REPLAY):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(round(start.elapsed_time(end) * 1e6))
    return {
        "order": check.ORDER,
        "calls": len(batches),
        "replays": check.REPLAY,
        "ns": times,
        "ids": accuracy.checksum(ids),
        "x": accuracy.checksum(x),
        "elements": gold.numel(),
        "m": m,
        "bytes": candidate.low.nbytes,
        "carrier_bytes": base.low.nbytes,
        "reference": accuracy.checksum(gold),
        "carrier": test_outputs(arms["A"][1], gold),
        "equal": test_outputs(arms["B"][1], gold),
    }


def panel(root, name, shape, mod, levels, lut):
    x = load(root, name, *shape)
    raw = mod.encode(x, lut)
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        actual = mod.encode(x, lut)
        torch.cuda.synchronize()
        times.append(perf_counter_ns() - start)
        ev.check(torch.equal(actual, raw), "Packed stream changed")
        del actual
    record = {
        "input": accuracy.checksum(x),
        "packed": accuracy.checksum(raw),
        "encode_ns": times,
        "shape": list(x.shape),
        "widths": {},
    }
    del x
    for bits in (2, 3):
        book = levels[bits - 2]
        prefix = raw[..., : 4 * bits].contiguous()
        # The carrier has exactly the same signs, code bits and scale.
        # Unused refinement bits are zero. Its wider table repeats levels.
        padded = torch.nn.functional.pad(prefix, (0, 4 * (4 - bits)))
        full = book.repeat(1, 8 // book.size(1))
        tile = mod.prepare(prefix, book, bits)
        carrier = mod.prepare(padded, full, 4)
        gold = mod.reference(prefix, book, bits)
        wide = mod.reference(padded, full, 4)
        ev.check(
            torch.equal(gold.view(torch.int16), wide.view(torch.int16)),
            "Carrier changed a weight",
        )
        row = {
            "book_bytes": tile.table.nbytes,
            "table_bytes": carrier.table.nbytes,
            "levels": book.view(torch.int16).tolist(),
            "packed": accuracy.checksum(prefix),
            "carrier_packed": accuracy.checksum(padded[..., : 4 * bits]),
            "materialized": accuracy.checksum(gold),
            "carrier_materialized": accuracy.checksum(wide),
        }
        del padded, wide, prefix
        row["cases"] = {}
        for d in check.WIDTH:
            t = measure(d, carrier, tile, gold)
            row["cases"][str(d)] = t
            print(name, bits, d, check.times(t, bits, d), flush=True)
        record["widths"][str(bits)] = row
        del tile, carrier, gold
    return record


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    pending = dst.with_suffix(".pending")
    ev.check(not pending.exists() and not dst.exists(), "Use a fresh result directory")
    r.setup()
    source = ev.read(a.inputs / "progressive/fit.json")
    fit.audit(source)
    anchor = source["modes"]["joint"]
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = import_module(api.__name__ + ".progressive")
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    torch.cuda.reset_peak_memory_stats()
    levels = tuple(
        torch.tensor(anchor["books"][str(k)], device="cuda", dtype=torch.int16).view(
            torch.bfloat16
        )
        for k in (2, 3, 4)
    )
    lut = mod.dictionary(levels)
    d.update(
        fit=fit.SPEC,
        weight=anchor["weight"],
        sample=source["samples"][1],
        experts=[128, 256],
        order=check.ORDER,
        layer=check.LAYER,
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        prefixes=held(a.root, mod, levels, lut),
        panels={},
    )
    study.equal(d["prefixes"], anchor["replay"], "CPU and CUDA prefixes differ")
    print("exact held-out stream", flush=True)
    for name, shape in check.SHAPES.items():
        d["panels"][name] = panel(a.root, name, shape, mod, levels, lut)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(d, a.inputs, True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inputs", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
