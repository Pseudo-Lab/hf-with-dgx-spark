"""Reproduce CPU interpreter conversion separately from GB10 timings.

From the package directory, run
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" python tests/ring_interpreter.py
"""

import os

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("Run with TRITON_INTERPRET=1")

import numpy as np
import torch
from test_ring import bf16, closed, costs

from ring_bench import triton_encode


def main():
    import runpy
    from pathlib import Path

    books = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "torch-ext/gb10_qwen4_lowbit/tc_books.py"
        )
    )["BOOKS"]
    for bits in [2, 3]:
        rng = np.random.default_rng(1934)
        x = bf16(rng.standard_normal((4, 32), dtype=np.float32))
        col = rng.random(x.shape, dtype=np.float32)
        prior = rng.random(x.shape, dtype=np.float32)
        scale = np.array([-0.625], np.float32)
        book = np.array(books[bits], dtype=np.float16).astype(np.float32)
        expected, _ = closed(costs(x, col, prior, scale, book), bits)
        values = (book * scale[0]) * col[:, :, None]
        chopped = (values.view(np.uint32) & 0xFFFF0000).view(np.float32)
        distances = ((x[:, :, None] - chopped) * prior[:, :, None]) ** 2
        truncated, _ = closed(distances, bits)
        tensors = [torch.from_numpy(t) for t in (x, col, prior, scale, book)]
        tensors[0] = tensors[0].bfloat16()
        original = triton_encode(*tensors, bits, 8).numpy()
        repaired = triton_encode(*tensors, bits, 8, software=True).numpy()
        np.testing.assert_array_equal(repaired, expected)
        if not np.array_equal(original, expected):
            np.testing.assert_array_equal(original, truncated)
        print(
            bits,
            "bits,",
            original.size,
            "symbols, differences with direct cast",
            np.count_nonzero(original != expected),
            "with explicit round-to-nearest-even",
            np.count_nonzero(repaired != expected),
        )


if __name__ == "__main__":
    main()
