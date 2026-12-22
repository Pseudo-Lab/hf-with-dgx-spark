"""FP32 accumulation in the GB10 single-row GEMV order."""

import triton
import triton.language as tl


@triton.jit
def _elements(x):
    even, odd = tl.split(tl.reshape(x, (x.shape[0], x.shape[1], 2, 2, 2)))
    a, b = tl.split(even)
    c, d = tl.split(odd)
    a0, a1 = tl.split(a)
    b0, b1 = tl.split(b)
    c0, c1 = tl.split(c)
    d0, d1 = tl.split(d)
    return a0, c0, b0, d0, a1, c1, b1, d1


@triton.jit
def serial8(w, x, carry):
    # Keep the eight FP32 FMAs explicit. Multiplying the whole panel
    # before splitting into lanes can round subnormals twice.
    a = _elements(w)
    b = _elements(x)
    for j in tl.static_range(8):
        carry = tl.fma(a[j], b[j], carry)
    return carry


@triton.jit
def adjacent16(weights, vector, R: tl.constexpr):
    x = tl.broadcast_to(vector[None, :], (R, 512))
    a, b = tl.split(tl.permute(tl.reshape(weights, (R, 32, 2, 8)), (0, 1, 3, 2)))
    c, d = tl.split(tl.permute(tl.reshape(x, (R, 32, 2, 8)), (0, 1, 3, 2)))
    left = serial8(a, c, tl.full((R, 32), 0.0, tl.float32))
    return serial8(b, d, left)


@triton.jit
def strided8(weights, vector, carry, R: tl.constexpr, L: tl.constexpr):
    x = tl.broadcast_to(vector[None, :], (R, 8 * L))
    a = tl.permute(tl.reshape(weights, (R, 8, L)), (0, 2, 1))
    b = tl.permute(tl.reshape(x, (R, 8, L)), (0, 2, 1))
    return serial8(a, b, carry)
