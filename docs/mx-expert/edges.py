"""Exercise all 22 CUDA Rust entry points without a Qwen 4 checkpoint."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import reference
from driver import Device, require
from replay import Activation, Weight, same, sha


def inputs():
    values = np.arange(65536, dtype=np.uint32)
    finite = (values & 0x7F80) != 0x7F80
    assert finite.sum() == 65280
    # First half covers every finite BF16 pattern including signed zeros.
    # Second half includes E2M1 midpoints with a shared scale of one.
    x = ((values * finite) << 16).view(np.float32)
    t = np.array(
        [
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5.0,
            -5.0,
        ],
        np.float32,
    )
    other = np.tile(t, 4096).reshape(32, 2048)
    other[0] = 0.0
    other[1] = -0.0
    other[2] = 6
    other[3] = np.tile([6.0, -6.0], 1024)
    other[4, ::32] = 6.5
    other[5, ::32] = 6.5625
    other[6::2, :1024] *= np.float32(2**-12)
    return np.concatenate([x.reshape(32, -1), other])


def matrix(n, k):
    rng = np.random.default_rng(449 + k)
    x = rng.integers(-32, 33, size=(n, k), dtype=np.int32).astype(np.float32) / 64
    x[0] = 0.25
    x[1] = -0.25
    x[2] = np.tile([1.0, -1.0], k // 2)
    x[3] = 0.0
    x[4::16] *= np.float32(2**-10)
    x[5::16] *= np.float32(2**4)
    return x


def exercise(device, bits):
    m = 64

    def both(name, x, w, *, gates=None):
        a = Activation(x)
        n, k = w.shape
        data = torch.zeros(m, k // 2, dtype=torch.uint8, device="cuda")
        scale = torch.zeros(m, k // 32, dtype=torch.uint8, device="cuda")
        y = torch.empty_like(x)
        pairs = [(name, x)] if gates is None else [(name, x), ("gate", gates)]
        for tag, src in pairs:
            data.fill_(255)
            scale.zero_()
            y.fill_(float("nan"))
            device.convert(tag, src, y, scale, expand=True)()
            same(y, a.dense, tag + " expansion")
            device.convert(tag, src, data, scale)()
            same(data.flatten(), a.data, tag + " codes")
            same(scale.flatten(), a.scales, tag + " scales")
        packed = Weight(w, bits)
        expect = torch.from_numpy(reference((a.i, a.e), (packed.i, packed.e)))
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        fp = torch.empty(m, n, dtype=torch.float32, device="cuda")
        for h in (1, 4):
            out.fill_(float("nan"))
            fp.fill_(float("nan"))
            device.project(bits, data, packed.raw, scale, out, h=h)()
            device.project(bits, data, packed.raw, scale, fp, h=h)()
            same(fp, expect.cuda(), name + " FP32")
            same(out, expect.bfloat16().cuda(), name + " BF16")
        return out, sha(fp), sha(out)

    up, u, v = both(
        "up", torch.from_numpy(inputs()).bfloat16().cuda(), matrix(1024, 2048)
    )
    gate, right = up.chunk(2, dim=1)
    mid = torch.nn.functional.silu(gate) * right
    require(torch.isfinite(mid).all().item(), "Nonfinite synthetic gate")
    _, p, q = both("down", mid, matrix(2048, 512), gates=up)
    print(bits, u, v, p, q, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembler", required=True, type=Path)
    args = parser.parse_args()
    require(__debug__, "Run without -O")
    torch.set_num_threads(1)
    torch.cuda.synchronize()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        device = Device(args.assembler)
        try:
            for bits in (3, 4):
                exercise(device, bits)
        finally:
            device.close()
    print("all 22 entry points passed", flush=True)


if __name__ == "__main__":
    main()
