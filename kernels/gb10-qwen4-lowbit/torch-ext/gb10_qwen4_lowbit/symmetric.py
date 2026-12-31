"""Groupwise INT8 for the small, sensitive dense part of sub-4-bit models.

Use original weights only, restoring BF16 before any multiply by an activation.
The scale costs 16 / 128 bits per element. The canonical representation is raw
signed bytes and FP16 scales in row order. The optional in-memory orders target
k mod 16 GEMV or the m16n8k16 warp layout, with no duplication of the weights.
"""

import torch
import triton
import triton.language as tl


class Symmetric(torch.nn.Module):
    bits = 8
    group = 128

    def __init__(self, shape, device):
        super().__init__()
        n, m, k = shape
        if min(n, m, k) <= 0 or m % 16 or k % 128 or n * m * k >= 2**31:
            raise ValueError("Use 16 by 128 tiles and signed 32-bit indexing")
        self.shape = tuple(shape)
        self.register_buffer(
            "low", torch.empty((n, m, k), device=device, dtype=torch.int8)
        )
        self.register_buffer(
            "scale", torch.empty((n, m, k // 128), device=device, dtype=torch.float16)
        )
        self.eval()

    @property
    def nbytes(self):
        return self.low.nbytes + self.scale.nbytes

    def reference(self, start=0, end=None):
        """Eager inverse. Keep intermediate FP32 tensors bounded on the LM head."""
        n, m, k = self.shape
        start, end, _ = slice(start, end).indices(n)
        out = self.low.new_empty((max(0, end - start), m, k), dtype=torch.bfloat16)
        for dst in out.split(2):
            if not dst.numel():
                continue
            sl = slice(start, start + dst.size(0))
            start += dst.size(0)
            x, s = self.low[sl], self.scale[sl]
            if getattr(self, "lane_words", False):
                x = x.view(-1, k // 128, 2, 16, 16, 4).permute(0, 3, 1, 2, 5, 4)
                s = s.view(-1, k // 128, 16).transpose(1, 2)
            elif getattr(self, "fragment_words", False):
                x = x.view(-1, k // 128, 8, 16, 4, 2, 2).permute(0, 3, 1, 2, 5, 4, 6)
                s = s.view(-1, k // 128, 16).transpose(1, 2)
            dst.copy_(
                (x.reshape(-1, 128).float() * s.reshape(-1, 1).float()).view_as(dst)
            )
        return out


@triton.jit
def _fit(W, Low, Scale):
    group = tl.program_id(0) * 4 + tl.arange(0, 4)
    loc = group[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(W + loc).to(tl.float32)
    peak = tl.max(tl.abs(x), 1)
    best = tl.full((4,), float("inf"), tl.float32)
    winner = tl.full((4, 128), 0.0, tl.float32)
    unit = tl.full((4,), 0.0, tl.float32)
    for trial in range(3):
        scale = peak / (127.0 + trial * 0.5)
        for _ in range(4):
            s = tl.maximum(scale, 5.960464477539063e-08).to(tl.float16).to(tl.float32)
            a = tl.minimum(tl.floor(tl.abs(x) / s[:, None] + 0.5), 127.0)
            q = tl.where(x < 0, -a, a)
            reconstructed = (q * s[:, None]).to(tl.bfloat16).to(tl.float32)
            delta = x - reconstructed
            mse = tl.sum(delta * delta, 1)
            keep = mse < best
            winner = tl.where(keep[:, None], q, winner)
            unit = tl.where(keep, s, unit)
            best = tl.minimum(best, mse)
            scale = tl.sum(x * q, 1) / tl.maximum(tl.sum(q * q, 1), 1.0)
    tl.store(Low + loc, winner.to(tl.int8))
    tl.store(Scale + group, unit)


@torch.no_grad()
def pack(w):
    if not (
        w.is_cuda
        and w.ndim == 3
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and not w.is_neg()
        and w.abs().amax() <= 64
    ):
        raise ValueError("Expected a finite contiguous CUDA BF16 matrix")
    out = Symmetric(w.shape, w.device)
    with torch.cuda.device(w.device):
        _fit[(w.numel() // 512,)](w, out.low, out.scale, num_warps=4)
    return out


def transform(w, *, fragments):
    if getattr(w, "fragment_words", False) or getattr(w, "lane_words", False):
        if bool(getattr(w, "fragment_words", False)) != fragments:
            raise ValueError("Incompatible weight order")
        return
    k = w.shape[-1]
    if fragments:
        x = w.low.view(-1, 16, k // 128, 8, 2, 4, 2).permute(0, 2, 3, 1, 5, 4, 6)
    else:
        x = w.low.view(-1, 16, k // 128, 2, 4, 16).permute(0, 2, 3, 1, 5, 4)
    s = w.scale.view(-1, 16, k // 128).transpose(1, 2)
    w.low = x.contiguous().view_as(w.low)
    w.scale = s.contiguous().view_as(w.scale)
    w.fragment_words = fragments
    w.lane_words = not fragments


@triton.jit
def _restore(W, Scale, Y, K: tl.constexpr, Layout: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    group = i // 128
    if Layout == 0:
        pos = i
        tag = group
    else:
        row = i // K
        tile = (row // 16) * (K // 128) + i % K // 128
        tag = tile * 16 + row % 16
        if Layout == 1:
            pair = i // 64 % 2
            col = (i % 16) * 4 + i // 16 % 4
            pos = ((tile * 2 + pair) * 16 + row % 16) * 64 + col
        else:
            step = i // 16 % 8
            col = (i // 2 % 4) * 4 + (i // 8 % 2) * 2 + i % 2
            pos = ((tile * 8 + step) * 16 + row % 16) * 16 + col
    q = tl.load(W + pos).to(tl.float32)
    s = tl.load(Scale + tag).to(tl.float32)
    tl.store(Y + i, q * s)


def restore(w):
    y = torch.empty_like(w.low, dtype=torch.bfloat16)
    layout = (
        2
        if getattr(w, "fragment_words", False)
        else int(getattr(w, "lane_words", False))
    )
    _restore[(y.numel() // 512,)](w.low, w.scale, y, w.shape[-1], layout, num_warps=4)
    return y


@triton.jit
def pair(word, s, i: tl.constexpr):
    shift = i * 16
    a = (word >> shift).to(tl.int8).to(tl.float32) * s
    b = (word >> (shift + 8)).to(tl.int8).to(tl.float32) * s
    lo = a.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    hi = b.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    return lo | (hi << 16)
