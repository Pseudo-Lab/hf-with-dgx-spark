"""Regenerate two FP16 codebooks from Gaussian noise. This script reads no model.

Viterbi over 16 states. Use a double intermediate followed by a
single cast for the multiply-add of these small numbers. This preserves
the fused rounding of the original GB10 CPU search. The running cost is single precision. An earlier
predecessor wins every tie. Quantization at the end makes the serialized
tables small enough to check in and independent of numerical libraries at
model load time.
"""

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np


def fit(x, bits, levels):
    n, length = x.shape
    symbols = 1 << bits
    total = np.zeros(n, dtype="float32")
    for y in x.T:
        total = (total + y.astype("float64") * y).astype("float32")
    scale = np.sqrt(total / length)
    dictionary = (scale[:, None].astype("float64") * levels).reshape(n, symbols, 16)
    index = np.arange(symbols * 16).reshape(symbols, 16) // symbols
    cost = np.full((n, 16), 1e20, dtype="float32")
    cost[:, 0] = 0.0
    choices = np.zeros((length, n, 16), dtype=np.uint8)
    for i, t in enumerate(x.T):
        delta = (t[:, None, None] - dictionary).astype("float32")
        candidate = (cost[:, index] + delta.astype("float64") * delta).astype("float32")
        choices[i] = np.argmin(candidate, axis=1)
        cost = candidate.min(1)
    last = cost.argmin(1)
    code = np.empty(x.shape, dtype=np.int32)
    rows = np.arange(n)
    for i in reversed(range(length)):
        code[:, i] = 16 * choices[i, rows, last].astype(np.int32) + last
        last = code[:, i] >> bits
    return code


def gaussian(bits):
    size = 16 << bits
    mult, offset, factor = {2: (25, 35, 1.09), 3: (15, 13, 1.19)}[bits]
    normal = NormalDist()
    b = np.roll(
        [
            normal.inv_cdf(((i * mult) % size + 0.5) / size) * factor
            for i in range(size)
        ],
        offset,
    ).astype("float32")
    for i in range(80):
        generator = np.random.default_rng(700 + i)
        weight = np.zeros(size)
        value = np.zeros(size)
        for shape in [(160, 128), (640, 32)]:
            z = generator.standard_normal(shape, dtype=np.float32)
            x = z / np.sqrt(np.mean(z * z, axis=1, keepdims=True))
            ids = fit(x, bits, b).ravel()
            weight += np.bincount(ids, minlength=size)
            value += np.bincount(ids, x.ravel(), minlength=size)
        alpha = (1 - i / 80) * 0.48 + 0.055
        b += alpha * (value - b * weight) / np.maximum(weight, 1)
    return tuple(b.astype("float16").tolist())


def render():
    lines = [
        '"""FP16 centroids from the synthetic source in gaussian_books.py."""',
        "",
        "BOOKS = {",
    ]
    for bits in (2, 3):
        lines.append(f"    {bits}: (")
        lines.extend("        " + str(x) + "," for x in gaussian(bits))
        lines.append("    ),")
    return "\n".join([*lines, "}", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--write", action="store_true", help="Replace the generated tables"
    )
    args = cli.parse_args()
    dest = Path(__file__).resolve().parent / "torch-ext/gb10_qwen4_lowbit/tc_books.py"
    tables = render()
    if args.write:
        dest.write_text(tables)
    if dest.read_text() != tables:
        raise ValueError("Synthetic codebooks changed")
    print("verified both dictionaries")
