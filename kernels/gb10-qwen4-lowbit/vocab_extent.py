"""GB10 reproducer for the 96-row GEMV reference change at the output head."""

import argparse
import base64
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import evidence as ev
import retrieval_check

OUT = ev.OUT.parent / "lossless128"
SEEDS = (741, 800, 1234, 984, 12135, 7135)
GEOMETRY = (
    (96, 0),
    (128, 0),
    (192, 0),
    (256, 0),
    (512, 0),
    (1024, 0),
    (2048, 0),
    (2560, 0),
    (8192, 0),
    (ev.V, 0),
    (ev.V, 40 * 2560 + 16),
    (ev.V, ev.V - 96),
)
WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
N = 32 * 96
SOURCES = {"vocab_extent.py", "tests/test_pairs.py"}
BUILDS = (ev.HERE,)


def digest(t):
    import torch

    return hashlib.sha256(
        t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def dispatch(x, w):
    """Collect only device kernel names and launch shapes, never the trace."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "extent.json"
        p.export_chrome_trace(str(path))
        kernels = [a for a in ev.read(path)["traceEvents"] if a.get("cat") == "kernel"]
    return [
        {"name": k["name"], "grid": k["args"]["grid"], "block": k["args"]["block"]}
        for k in kernels
    ]


def sweep(x, raw):
    """Round every FP32 addition in a known order, then round once to BF16."""
    import torch

    products = x.cpu().float().view(32, 1, 2048) * raw.cpu().float().view(1, 96, 2048)
    for width in WIDTHS:
        lanes = torch.zeros(32, 96, width)
        for vector in products.view(32, 96, -1, width).unbind(2):
            lanes.add_(vector)
        while lanes.size(2) > 1:
            left, right = lanes.chunk(2, dim=2)
            lanes = left + right
        yield width, lanes[:, :, 0].bfloat16()


def packed(t):
    import torch

    return base64.b64encode(
        t.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).decode("ascii")


def capture():
    from importlib import import_module

    import torch
    from kernels import get_local_kernel

    import record
    import study

    record.setup()
    data = record.environment([ev.HERE / name for name in sorted(SOURCES)])
    # Source keys include the test directory to keep historical lookups unambiguous.
    data["sources"] = {
        name: data["sources"][Path(name).name] for name in sorted(SOURCES)
    }
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)}, runs=[], launch=[]
    )
    api = get_local_kernel(ev.HERE / "build")
    pairs = import_module(api.__name__ + ".pairs")
    dev = torch.device("cuda", 0)
    ev.check(api.checks.supported(dev), "Requires the pinned GB10 runtime")
    binding = api.front.qualify(dev)
    ev.check(binding is not None, "Missing CUDA Rust backend")
    full = torch.zeros(ev.V, 2048, device=dev, dtype=torch.bfloat16)
    for seed in SEEDS:
        torch.manual_seed(seed)
        weights = torch.randn(2, 48, 2048, device=dev, dtype=torch.bfloat16)
        weights[..., ::128] = 2**21
        weights[..., 1::128] = -(2**-19)
        x = torch.randn(32, 2048, device=dev, dtype=weights.dtype)
        x[0].zero_()
        x[16].fill_(-0.0)
        x[31, ::3] *= 2**16
        raw = weights.view(-1, 2048)
        w = api.lossless.encode(weights)
        api.lanes.transform(w)
        ev.check(digest(w.reference()) == digest(weights), "Weight round trip")

        def proj(backend, w=w, x=x):
            return torch.cat([pairs.project(backend, p, w) for p in x.split(16)])

        baseline = proj(binding)
        row = {
            "seed": seed,
            "x": digest(x),
            "weights": digest(weights),
            "d16": packed(baseline),
            "triton": digest(proj(None)),
            "d32": digest(pairs._vocab12(binding, x, w)),
            "results": [],
            "trees": [
                {"width": width, "digest": digest(y)} for width, y in sweep(x, raw)
            ],
        }
        full.zero_()
        # Reuse the same allocation for all padded operands. The first call uses
        # the original unpadded tensor, as in test_verbatim_vocabulary.
        for extent, offset in GEOMETRY:
            full[offset : offset + 96].copy_(raw)
            operand = raw if extent == 96 else full[:extent]
            if seed == SEEDS[0] and offset == 0:
                data["launch"].append(
                    {"rows": extent, "kernels": dispatch(x[2:3], operand)}
                )
            y = torch.cat(
                [
                    torch.nn.functional.linear(p, operand)[:, offset : offset + 96]
                    for p in x.split(1)
                ]
            )
            if extent == 96:
                row["serial96"] = packed(y)
            row["results"].append(
                {"rows": extent, "offset": offset, "digest": digest(y)}
            )
        data["runs"].append(row)
    data["verified"] = ev.fingerprint(data)
    return data


def unpack(value):
    raw = base64.b64decode(value, validate=True)
    ev.check(len(raw) == N * 2, "Truncated BF16 array")
    return hashlib.sha256(raw).hexdigest(), struct.unpack("<" + "H" * N, raw)


def compare(row):
    base, a = unpack(row["d16"])
    small, b = unpack(row["serial96"])
    ev.sha(row["weights"])
    ev.sha(row["x"])
    ev.check(base == row["d32"] == row["triton"], "D16, D32 and Triton mismatch")
    matching = {"small": [], "full": []}
    for rec, w in zip(row["trees"], WIDTHS, strict=True):
        ev.sha(rec["digest"])
        ev.check(rec["width"] == w, "Reduction width")
        if rec["digest"] == base:
            matching["full"].append(w)
        if rec["digest"] == small:
            matching["small"].append(w)
    ev.check(16 in matching["full"], "CPU 16-lane reduction mismatch")
    for item, (extent, offset) in zip(row["results"], GEOMETRY, strict=True):
        ev.check(
            item
            == {
                "rows": extent,
                "offset": offset,
                "digest": small if extent <= 512 else base,
            },
            f"Unexpected serial BF16 values at rows={extent}, offset={offset}",
        )
    diff = [
        [i // 96, i % 96, u, v]
        for i, (u, v) in enumerate(zip(a, b, strict=True))
        if u != v
    ]
    return {"seed": row["seed"], "diff": diff, "matching": matching}


def audit(data, ref, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=BUILDS)
    ev.check(
        data["build"][ev.HERE.name] == ref["build"][ev.HERE.name],
        "Different head builds",
    )
    for sample, rows in zip(
        data["launch"], [n for n, offset in GEOMETRY if not offset], strict=True
    ):
        ev.check(sample["rows"] == rows and sample["kernels"], "Missing launch")
        for k in sample["kernels"]:
            ev.check(
                k["name"]
                and all(
                    len(z) == 3 and all(type(t) is int and t > 0 for t in z)
                    for z in (k["grid"], k["block"])
                ),
                "Missing dispatch",
            )
    ev.check(tuple(r["seed"] for r in data["runs"]) == SEEDS, "Seed set")
    summary = [compare(r) for r in data["runs"]]
    ev.check(
        [len(s["diff"]) for s in summary] == [5, 1, 0, 0, 0, 2],
        "Original discrepancy lost",
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    path = a.folder / "extent.json"
    if a.capture:
        import torch

        a.folder.mkdir(parents=True, exist_ok=True)
        ev.check(not path.exists(), "Choose a fresh destination")
        with torch.inference_mode():
            data = capture()
        ref = data
    else:
        data = ev.read(path)
        ref = ev.read(a.folder / "full.json")
    summary = audit(data, ref, a.git)
    if a.capture:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
