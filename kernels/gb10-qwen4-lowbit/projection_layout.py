"""Address controls for the BF16 projections, CPU model of the reference lane reduction."""

import hashlib
import random
import struct

SHAPES = ((2048, 4096), (8192, 2048), (4096, 2048))
OFFSETS = tuple(range(9))
WIDTHS = (1, 2, 4, 6, 8)


def triples():
    rng = random.Random(789)
    for m, k in SHAPES:
        draws = [rng.sample(range(k), 3) for _ in range(m)]
        spans = [2**i for i in range(12) if 2**i < k]
        axes = [(0, i, j) for i in spans for j in spans if i != j]
        yield (m, k), (axes + draws)[:m]


def order(columns, lanes):
    """The two large terms must cancel before encountering the one.

    A lane first receives its columns in increasing order. The lane
    sums are then combined by halving the distance each step. Any
    addition of the one to a nonzero partial rounds the one away.
    """
    a, b, c = columns
    if lanes not in (16, 32):
        raise ValueError("unexpected lane count")
    dist = 1
    while dist < lanes:
        if (a ^ b) & dist:
            return 0
        if (b ^ c) & dist:
            return 1
        dist *= 2
    return int(c > max(a, b))


def packed(results):
    """One bit per output. One is +1.0. Zero is positive zero."""
    if len(results) % 8 or any(x not in (0, 1) for x in results):
        raise ValueError("unexpected value")
    return bytes(
        sum(x << j for j, x in enumerate(results[t : t + 8]))
        for t in range(0, len(results), 8)
    ).hex()


def words(results):
    return hashlib.sha256(
        b"".join(struct.pack("<H", int(v) * 0x3F80) for v in results)
    ).hexdigest()
