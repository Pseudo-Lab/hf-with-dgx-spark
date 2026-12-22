"""CPU reference for GB10 three- and four-bit inline-scale experts.

Every row of B uses a three-exponent window. For each eight-tuple of K,
the parity constraint carries a single exponent bit for another row of
the same 32x64 tile. No actual inference inputs are used in fitting B.
"""

import json
import struct

import numpy as np

F2 = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int32)


def originals(path, layer, expert, kind):
    """Address a single BF16 expert without loading an entire shard."""
    if not (
        0 <= layer < 40 and 0 <= expert < 256 and kind in ("gate_up_proj", "down_proj")
    ):
        raise ValueError("Unexpected expert")
    key = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
    idx = json.loads((path / "model.safetensors.index.json").read_text())
    name = idx["weight_map"][key]
    if "/" in name or not name.endswith(".safetensors"):
        raise ValueError("Unexpected shard name")
    shard = path / name
    with shard.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 100_000_000:
            raise ValueError("Invalid header length")
        h = json.loads(f.read(n))[key]
        assert h["dtype"] == "BF16"
        ne, n, k = h["shape"]
        assert ne == 256 and (n, k) in ((1024, 2048), (2048, 512)) and 0 <= expert < ne
        f.seek(h["data_offsets"][0] + n * k * 2 * expert, 1)
        w = np.frombuffer(f.read(n * k * 2), dtype="<u2").reshape(n, k)
    return (w.astype(np.uint32) << 16).view(np.float32)


def words(a):
    x = a.astype(np.uint32).reshape(*a.shape[:-1], a.shape[-1] // 8, 8)
    return np.bitwise_or.reduce(x << (np.arange(8, dtype=np.uint32) * 4), axis=-1)


def pack_a(code, scale):
    n, k = code.shape
    a = words(code).reshape(n // 16, 2, 8, k // 64, 2, 4).transpose(0, 3, 4, 1, 2, 5)
    s = scale.view("<u2").reshape(n // 16, 16, k // 64).transpose(0, 2, 1)
    return a.copy(), s.copy()


def encode(x):
    n, k = x.shape
    assert (
        x.dtype == np.float32
        and np.isfinite(x).all()
        and (x.view(np.uint32) & 65535).max() == 0
    )
    x = x.reshape(n, k // 32, 32)
    p = (np.abs(x).view(np.uint32) >> 16).max(axis=2).astype(np.int32)
    e = np.minimum(((p + 47) >> 7) - 2, 156)
    lo = np.maximum(e.max(axis=1, keepdims=True), 100) - 3
    e = np.maximum(e, lo)
    t = np.ldexp(abs(x), 127 - e[:, :, None], dtype=np.float64)
    cap = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    c = np.searchsorted(cap, t)
    c += ((c & 1) == 1) & (cap[np.minimum(c, 6)] == t)
    code = (c | (np.signbit(x).astype(np.int32) << 3)).astype(np.uint8)
    integers = (F2[c] * np.where(code < 8, 1, -1).astype(np.int32)) << (e - lo)[
        :, :, None
    ]
    return (
        code.reshape(n, k),
        e.astype(np.uint8),
        integers.reshape(n, k),
        lo[:, 0] - 128,
    )


def pack_activation(code, scale):
    a, s = pack_a(code, scale)
    a = a.transpose(0, 1, 3, 4, 5, 2).copy()
    return a, s


def level_table(bits):
    if bits == 3:
        return np.array([1, 4, 6, 7], dtype=np.uint8)
    if bits == 4:
        return np.arange(8, dtype=np.uint8)
    raise ValueError(bits)


def parity_bits(codes, bits):
    return ((codes >> (4 - bits)) ^ (codes >> 3)) & 1


def payload_scales(scale):
    n, g = scale.shape
    if scale.min() < 112 or scale.max() > 127:
        raise ValueError("scale overflows inline field")
    y = (scale - 112).reshape(n // 32, 4, 8, g).transpose(0, 2, 3, 1)
    return np.stack([(y >> q) & 1 for q in range(4)], axis=1).reshape(n, g, 4)


def weights(x, bits, inline=True):
    n, k = x.shape
    if x.dtype != np.float32 or n % 32 or k % 64 or not np.isfinite(x).all():
        raise ValueError("Need finite weights, rows in 32s, columns in 64s")
    v = x.reshape(n, k // 32, 32)
    vals = F2[level_table(bits)].astype(np.float64) * 0.5
    cuts = (vals[:-1] + vals[1:]) * 0.5
    # Search four overlapping 3-exponent windows for every output row.
    # Match groups first and then constrain each eight-tuple's parity.
    power = np.frexp(np.max(abs(x), axis=1))[1] - 1
    lo = (power - 6).clip(-15, -5)
    errors = []
    for i in range(6):
        scale = np.ldexp(np.ones((n, 1, 1)), lo[:, None, None] + i)
        nearest = vals[np.searchsorted(cuts, abs(v) / scale)]
        errors.append(np.sum((nearest * scale - abs(v)) ** 2, axis=2))
    E = np.asarray(errors)
    sets = np.stack(
        [np.minimum.reduce(E[i : i + 3], axis=0).sum(axis=1) for i in range(4)], axis=0
    )
    start = np.argmin(sets, axis=0).astype(np.int32)
    window = E[start[:, None] + np.arange(3), np.arange(n)[:, None], :]
    shift = np.argmin(window, axis=1).astype(np.int32)
    bottom = lo + start
    exp = bottom[:, None] + shift
    scale = (exp + 127).astype(np.uint8)
    signed = np.ldexp(v.astype(np.float64), -exp[:, :, None])

    def digits(idx, neg):
        return (idx.astype(np.uint8) << (4 - bits)) | (neg.astype(np.uint8) << 3)

    def as_int(q):
        mag = (q & 7) >> (4 - bits)
        unit = F2[level_table(bits)[mag]]
        return np.where((q & 8) != 0, -unit, unit).astype(np.int32)

    neg = np.signbit(v)
    idx = np.searchsorted(cuts, np.abs(signed))
    code = digits(idx, neg)
    if inline:
        target = payload_scales(scale)
        have = np.bitwise_xor.reduce(
            parity_bits(code, bits).reshape(n, k // 32, 4, 8), axis=-1
        )
        different = target != have
        # Nearest opposite parity on the same side, or cross zero.
        alt = np.zeros_like(code)
        add = np.full(code.shape, np.inf)
        orig = (signed - as_int(code) * 0.5) ** 2
        for below in [True, False]:
            j = np.maximum(idx - 1, 0) if below else np.minimum(idx + 1, len(vals) - 1)
            other = digits(j, np.logical_xor(neg, (idx == 0) & below))
            loss = (signed - as_int(other) * 0.5) ** 2 - orig
            use = (idx != len(vals) - 1 if not below else True) & (loss < add)
            alt[use] = other[use]
            add[use] = loss[use]
        assert (add >= -1e-12).all()
        p = np.argmin(add.reshape(n, k // 32, 4, 8), axis=-1)
        use = (p[..., None] == np.arange(8)) & different[..., None]
        use = use.reshape(code.shape)
        code[use] = alt[use]
        assert np.array_equal(
            np.bitwise_xor.reduce(
                parity_bits(code, bits).reshape(n, k // 32, 4, 8), axis=-1
            ),
            target,
        )
    i = as_int(code) << shift[:, :, None]
    assert np.max(abs(i)) <= 48
    y = np.ldexp(i.astype(np.float64), bottom[:, None, None] - 1)
    nse = np.sum((x.reshape(y.shape) - y) ** 2) / np.sum(x.astype(np.float64) ** 2)
    return code.reshape(n, k), scale, i.reshape(n, k), bottom - 1, nse


def packed(code, scale, bits, inline=True):
    n, k = code.shape
    a = (
        words(code)
        .reshape(n // 32, 4, 8, k // 64, 2, 4)
        .transpose(0, 3, 4, 1, 2, 5)
        .copy()
    )
    sc = scale.view("<u2").reshape(n // 32, 4, 8, k // 64).transpose(0, 3, 2, 1).copy()
    if bits == 3:
        assert not np.any(a & 0x11111111)
        c = a[:, :, :, :3].copy()
        for j in range(3):
            c[:, :, :, j] |= (a[:, :, :, 3] >> (j + 1)) & 0x11111111
    else:
        c = a.copy()
    if inline:
        assert c.nbytes * 8 == n * k * bits
    native = level_table(bits)[(code & 7) >> (4 - bits)] | (code & 8)
    expanded = (
        words(native)
        .reshape(n // 32, 4, 8, k // 64, 2, 4)
        .transpose(0, 3, 4, 1, 2, 5)
        .copy()
    )
    return c, expanded, sc


def decode_payload(c, bits):
    if bits == 3:
        m = 0x11111111
        b = np.zeros((*c.shape[:3], 4, *c.shape[4:]), np.uint32)
        b[:, :, :, :3] = c & 0xEEEEEEEE
        for j in range(3):
            b[:, :, :, 3] |= (c[:, :, :, j] & m) << (j + 1)
    else:
        b = c.copy()
    f = np.zeros((c.shape[0], c.shape[1], 2, 8, 4), dtype=np.uint16)
    for q in range(4):
        u = b[:, :, :, q]
        parity = np.bitwise_count(u & (0xAAAAAAAA if bits == 3 else 0x99999999)) & 1
        f |= parity.astype(np.uint16) << q
    f += 112
    if bits == 3:
        u, v = (b >> 1) & m, (b >> 2) & m
        b = (b & 0x88888888) | ((u | v) << 2) | (v << 1) | ((~(u ^ v)) & m)
    return b, f[:, :, 0] | (f[:, :, 1] << 8)


def dequant(i, e, sign=None):
    """All representable levels in these windows are exact BF16 values."""
    y = np.ldexp(i.astype(np.float32), e[:, None])
    return np.copysign(y, sign) if sign is not None else y


def reference(a, b):
    """Scale the exact dot of bounded integers. No FP4 or CUDA dependency."""
    i, e = a
    j, f = b
    k = i.shape[1]
    if (
        k not in (512, 2048)
        or j.shape[1] != k
        or i.dtype != np.int32
        or j.dtype != np.int32
    ):
        raise ValueError("Wrong integer operands")
    if np.max(abs(i.astype(np.int64))) > 96 or np.max(abs(j.astype(np.int64))) > 48:
        raise ValueError("Out of exact range")
    if not (-31 <= e.min() <= e.max() <= 25 and -16 <= f.min() <= f.max() <= -3):
        raise ValueError("Unexpected exponent window")
    # Every sum of any subset has magnitude at most 2048*96*48.
    # Binary64 BLAS accumulates small integers exactly on the test host.
    r = i.astype(np.float64) @ j.astype(np.float64).T
    for row in {0, len(i) // 2, len(i) - 1}:
        assert np.array_equal(r[row], j.astype(np.int64) @ i[row].astype(np.int64))
    return np.ldexp(r, e[:, None] + f).astype(np.float32)
