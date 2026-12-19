"""Weight-only ternary and signed residual planes for a CPU reconstruction study."""

import numpy as np


def hadamard(x):
    """Normalized Sylvester transform, independently on the last axis."""
    if x.ndim != 2 or x.dtype != np.float32:
        raise ValueError("Expected a two-dimensional float32 input")
    n = x.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError("The residual width must be a power of two")
    t = x.copy(order="C")
    for j in range(n.bit_length() - 1):
        v = t.reshape(-1, 2, 1 << j)
        a, b = v[:, 0, :], v[:, 1, :]
        z = a.copy()
        np.add(z, b, out=a)
        np.subtract(z, b, out=b)
    return t * np.float32(1 / np.sqrt(n))


def basis(x, part, signs, *, inverse=False):
    m = x if part == "gate_up" else x.T
    if part not in ("gate_up", "down") or m.shape[-1] != signs.size:
        raise ValueError("Expected a residual dimension and signs")
    rotated = hadamard(m) * signs if inverse else hadamard(m * signs)
    return rotated if part == "gate_up" else rotated.T


def fit(x, *, binary=False):
    """Fit the first maximum in decreasing absolute order and store FP16 scales."""
    if x.ndim != 2 or x.dtype != np.float32 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty float32 vectors")
    z = np.abs(x)
    if binary:
        a = z.mean(axis=1, keepdims=True, dtype=np.float64)
        digits = (x >= 0).astype(np.uint8)
    else:
        vals = np.sort(z, axis=1)[:, ::-1]
        sums = np.cumsum(vals, dtype=np.float64, axis=1)
        count = np.arange(1, z.shape[-1] + 1, dtype=np.float64)
        idx = np.argmax(sums * sums / count, axis=1)
        a = (sums[np.arange(len(z)), idx] / (idx + 1))[:, None]
        digits = np.where(z > a * 0.5, np.where(x < 0, 0, 2), 1).astype(np.uint8)
    scales = a.astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("Scale does not fit in FP16")
    return digits, scales


def plane(digits, scales, *, binary=False):
    if (
        digits.ndim != 2
        or digits.dtype != np.uint8
        or not digits.size
        or digits.max() > (1 if binary else 2)
    ):
        raise ValueError("Unexpected digits")
    if scales.shape != (len(digits), 1) or scales.dtype != np.dtype("<f2"):
        raise ValueError("Expected one FP16 scale per vector")
    if binary:
        payload = np.packbits(digits, axis=1, bitorder="little")
    else:
        # Five trits fit in a byte. End padding is zero and belongs
        # to the same vector, never to the following row or column.
        pad = (-digits.shape[1]) % 5
        groups = np.pad(digits, ((0, 0), (0, pad))).reshape(len(digits), -1, 5)
        payload = (groups * np.array([1, 3, 9, 27, 81], np.uint8)).sum(
            axis=2, dtype=np.uint8
        )
    return scales.tobytes() + payload.tobytes()


def unpack(data, shape, *, binary=False):
    m, n = shape
    w = 8 if binary else 5
    if m <= 0 or n <= 0 or len(data) != m * (2 + (n + w - 1) // w):
        raise ValueError("Incorrect payload length")
    scales = np.frombuffer(data, "<f2", count=m).reshape(m, 1)
    buf = np.frombuffer(data, np.uint8, offset=m * 2).reshape(m, -1)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid scales")
    if not binary and buf.max() > 242:
        raise ValueError("Unknown trit byte")
    if binary:
        digits = np.unpackbits(buf, axis=1, bitorder="little")
    else:
        # Decode independently by repeated quotient and remainder.
        digits = np.empty((m, buf.shape[1] * w), dtype=np.uint8)
        for k in range(w):
            buf, digits[:, k::w] = np.divmod(buf, 3)
    if digits[:, n:].any():
        raise ValueError("Nonzero padding")
    return digits[:, :n], scales


def encode(x, *, binary=False):
    digits, scales = fit(x, binary=binary)
    payload = plane(digits, scales, binary=binary)
    got, stored = unpack(payload, x.shape, binary=binary)
    if not (
        np.array_equal(got, digits)
        and np.array_equal(stored.view("<u2"), scales.view("<u2"))
    ):
        raise ValueError("Lossy plane serialization")
    levels = got.astype(np.float32) * (2 if binary else 1) - 1
    return payload, levels * stored.astype(np.float32)
