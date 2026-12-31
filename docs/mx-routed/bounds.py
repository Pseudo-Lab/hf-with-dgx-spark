"""Graph replay and output-order checks for the private W4 model probe.

Use the first layer's verified W4 bank. All indices are constructed here.
The full sweep also checks the host scheduling formula at the largest size.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grouped import Device, bank, require


def same(y, x):
    require(
        y.dtype == x.dtype == torch.bfloat16
        and y.shape == x.shape
        and torch.isfinite(y).all().item()
        and torch.equal(y.view(torch.int16), x.view(torch.int16)),
        "Projection or routing changed",
    )


def schedules(d):
    patterns = []
    for slots in (8, 16, 24, 512, 1024, 16384, 262144):
        for counts in (
            [slots] + [0] * 255,
            [0] * 255 + [slots],
            [(slots + i) // 256 for i in range(256)],
        ):
            ends = torch.tensor(counts, device=d.device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            for tile in (16, 64):
                plan = d.plan(ends, slots, tile).tolist()
                start = 0
                check = [0] * len(plan)
                for expert, n in enumerate(counts):
                    for j in range(0, n, tile):
                        position = (start + (tile - 1) * expert) // tile + j // tile
                        require(check[position] == 0, "Collision")
                        check[position] = (
                            ((start + j) << 32) | (min(n - j, tile) << 8) | expert
                        )
                    start += n
                require(start == slots and plan == check, "Schedule mismatch")
                patterns.append(len(plan))
    return len(patterns)


def test(d, w, n, quick):
    labels = torch.empty(n, 8, dtype=torch.int64, device=d.device)
    x = torch.empty(n, 2048, dtype=torch.bfloat16, device=d.device)
    # Operations share input addresses but use independent output allocations.
    shapes = ((2, 1), (4, 8), (1, 2), (8, 4))
    calls = {"first": lambda: d.single_token(x, w, labels)}
    for split in shapes:
        calls[f"split{split[0]}-{split[1]}"] = lambda split=split: d.vector(
            x, w, labels, split
        )

    def fill(i):
        x.normal_(0, 0.375)
        if i == 0:
            x[0].zero_()
            labels.copy_(torch.arange(8, device=d.device)[None, :])
        if i == 1:
            x[0, ::5].fill_(-0.0)
            x[0, 1::5].fill_(2**-126)
            x[0, 2::5].fill_(0.375)
            labels.copy_(255 - torch.arange(8, device=d.device)[None, :])
        if i == 2:
            # Around the half-way cases between E2M1 values.
            values = torch.tensor(
                [0.0, 0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0], device=d.device
            )
            x[0].copy_(values.repeat(256))
            labels.copy_(torch.arange(0, 256, 32, device=d.device)[None, :])
        if i >= 3:
            labels.copy_(torch.randn(n, 256, device=d.device).topk(8).indices)
        require(labels.min().item() >= 0 and labels.max().item() < 256, "Bad test data")

    fill(0)
    for fn in calls.values():
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=d.stream):
        outputs = {k: f() for k, f in calls.items()}
    rows = []
    for i in range(2 if quick else 6):
        fill(i)
        expected = d.single_token(x, w, labels, reference=True)
        graph.replay()
        for y in outputs.values():
            same(y, expected)
        for tile in (16, 64):
            y, order = d.sorted(x, w, labels, tile=tile)
            same(y, expected[order])
        rows.append(
            hashlib.sha256(expected.view(torch.uint8).cpu().numpy()).hexdigest()
        )
    return rows


def prompt(d, weights, n):
    """Cover grouped prompt boundaries, including long and highly skewed routes."""
    x = torch.randn((n, 2048), device=d.device, dtype=torch.bfloat16) * 0.375
    labels = torch.randn(n, 256, device=d.device).topk(8).indices
    if n != 32768:
        labels[: min(67, n)] = torch.arange(255, 247, -1, device=d.device)
    expected, p = d.sorted(x, weights, labels, reference=True)
    # Independently check gather order before using the grouped result.
    ids = labels.reshape(-1)
    require(
        torch.equal(ids[p], ids.sort().values)
        and torch.equal(p.sort().values, torch.arange(n * 8, device=d.device)),
        "Bad route permutation",
    )
    for tile in (16, 64):
        result, order = d.sorted(x, weights, labels, tile=tile)
        require(torch.equal(p, order), "Changed expert order")
        same(result, expected)
        del result
    return hashlib.sha256(expected.view(torch.uint8).cpu().numpy()).hexdigest()


def independent(d, bank0, root):
    """Repack original experts on CPU and compare both staged and fused arithmetic.

    Neither CUDA expansion nor Rust quantization contributes to the target.
    Only SiLU and the BF16 product use ordinary PyTorch on the GPU.
    """
    sys.path.insert(0, str(HERE.parent / "mx-expert"))
    import codec
    import numpy as np

    experts = [0, 1, 31, 32, 127, 128, 254, 255]
    ids = torch.tensor([experts], device=d.device)
    x = torch.randn((1, 2048), device=d.device, dtype=torch.bfloat16) * 0.375
    values = x.expand(8, -1).contiguous()
    digests = {}
    source = []
    for key, kind, weights in zip(
        ("up", "down"), ("gate_up_proj", "down_proj"), bank0, strict=True
    ):
        z = (
            values
            if key == "up"
            else torch.nn.functional.silu(values[:, :512]) * values[:, 512:]
        )
        cpu = z.float().cpu().numpy()
        _, _, a, e = codec.encode(cpu)
        rounded = torch.from_numpy(codec.dequant(a, e, cpu)).to(
            device=d.device, dtype=torch.bfloat16
        )
        same(d.round(key, values), rounded)
        dense = d.expand(weights, key, ids)
        out = []
        for j, index in enumerate(experts):
            w = codec.originals(root, 0, index, kind)
            code, scale, b, f, _ = codec.weights(w, 4)
            raw = codec.packed(code, scale, 4)[0].tobytes()
            require(
                raw == weights.reshape(256, -1)[index].cpu().numpy().tobytes(),
                "Different reference codes",
            )
            source.append(hashlib.sha256(raw).hexdigest())
            actual = codec.dequant(
                b, f, np.where(code >= 8, -1.0, 1.0).astype(np.float32)
            )
            same(
                dense[j],
                torch.from_numpy(actual).to(device=d.device, dtype=torch.bfloat16),
            )
            out.append(codec.reference((a[j : j + 1], e[j : j + 1]), (b, f)))
        y = np.concatenate(out)
        values = torch.from_numpy(y).to(device=d.device, dtype=torch.bfloat16)
        digests[key] = hashlib.sha256(y.tobytes()).hexdigest()
    for actual in (
        d.vector(x, bank0, ids, (2, 1)),
        d.single_token(x, bank0, ids),
        d.single_token(x, bank0, ids, reference=True),
    ):
        same(actual, values)
    return {
        "index": experts,
        "matrices": source,
        "fp32": digests,
        "output": hashlib.sha256(values.view(torch.uint8).cpu().numpy()).hexdigest(),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--assembler", type=Path, required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    require(__debug__, "Run without -O")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(91852)
    with torch.cuda.stream(torch.cuda.Stream()):
        d = Device(a.assembler)
        try:
            w = bank(a.cache, 0)
            results = {"schedules": schedules(d)}
            for n in (1,) if a.quick else range(1, 17):
                results[str(n)] = test(d, w, n, a.quick)
            if not a.quick:
                results["oracle"] = independent(d, w, a.root)
                results["prefill"] = {
                    str(n): prompt(d, w, n)
                    for n in (
                        13,
                        16,
                        17,
                        31,
                        32,
                        33,
                        63,
                        64,
                        65,
                        255,
                        256,
                        257,
                        2048,
                        32768,
                    )
                }
        finally:
            d.close()
    print("passed", json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
