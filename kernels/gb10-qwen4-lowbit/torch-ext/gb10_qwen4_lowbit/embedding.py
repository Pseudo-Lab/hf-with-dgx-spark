"""Calibration-free row quantization for the 128-channel Qwen4 n-gram table."""

import itertools
import math
from functools import cache

import torch
import triton
import triton.language as tl


@cache
def levels(bits):
    """Lloyd–Max centroids of a fixed standard normal distribution."""
    if type(bits) is not int or bits not in (2, 3, 4):
        raise ValueError("Use a 2, 3 or 4 bit table")
    n = 1 << bits

    def density(z):
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    def cdf(z):
        return 0.5 * math.erfc(-z / math.sqrt(2))

    values = [(i + 0.5 - n / 2) * 5 / n for i in range(n)]
    for _ in range(1024):
        edges = [
            -math.inf,
            *[(a + b) * 0.5 for a, b in itertools.pairwise(values)],
            math.inf,
        ]
        nxt = [
            (density(a) - density(b)) / (cdf(b) - cdf(a))
            for a, b in itertools.pairwise(edges)
        ]
        if max(abs(x - y) for x, y in zip(nxt, values)) < 1e-12:
            break
        values = nxt
    return tuple(values)


@triton.jit
def _encode(W, Low, High, Scale, Levels, Edges, B: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 128)
    w = tl.load(W + row[:, None] * 128 + col[None, :]).to(tl.float32)
    scale = tl.sqrt(tl.sum(w * w, 1) / 128)
    best = tl.full((R,), float("inf"), tl.float32)
    best_s = tl.full((R,), 0.0, tl.float32)
    best_q = tl.full((R, 128), 0, tl.int32)
    for i in range(5):
        s = scale.to(tl.float16).to(tl.float32)
        q = tl.full((R, 128), 0, tl.int32)
        for j in tl.static_range((1 << B) - 1):
            q += (w >= (s * tl.load(Edges + j))[:, None]).to(tl.int32)
        v = tl.load(Levels + q)
        diff = (v * s[:, None]).to(tl.bfloat16).to(tl.float32) - w
        mse = tl.sum(diff * diff, 1)
        keep = mse < best
        best_s = tl.where(keep, s, best_s)
        best_q = tl.where(keep[:, None], q, best_q)
        best = tl.minimum(best, mse)
        scale = tl.sum(w * v, 1) / tl.sum(v * v, 1)
    tl.store(Scale + row, best_s)
    q8 = tl.reshape(best_q, (R * 16, 8))
    lane = tl.arange(0, 8)
    word = tl.program_id(0) * R * 16 + tl.arange(0, R * 16)
    if B == 4:
        tl.store(Low + word, tl.sum(q8 << (4 * lane[None, :]), 1))
    else:
        tl.store(Low + word, tl.sum((q8 & 3) << (2 * lane[None, :]), 1))
        if B == 3:
            tl.store(High + word, tl.sum((q8 >> 2) << lane[None, :], 1))


@triton.jit
def _lookup(Ids, Low, High, Scale, Levels, Out, N: tl.constexpr, B: tl.constexpr):
    slot = tl.program_id(0)
    # Row offsets can exceed INT_MAX on the full table.
    row = tl.load(Ids + slot).to(tl.int64)
    valid = (row >= 0) & (row < N)
    words = row * 16 + tl.arange(0, 16)
    low = tl.load(Low + words, mask=valid, other=0).to(tl.int32)
    i = tl.arange(0, 8)
    if B == 4:
        q = (low[:, None] >> (4 * i[None, :])) & 15
    else:
        q = (low[:, None] >> (2 * i[None, :])) & 3
        if B == 3:
            high = tl.load(High + words, mask=valid, other=0).to(tl.int32)
            q = q | (((high[:, None] >> i[None, :]) & 1) << 2)
    scale = tl.load(Scale + row, mask=valid, other=0.0).to(tl.float32)
    result = tl.load(Levels + tl.reshape(q, (128,))) * scale
    tl.store(Out + slot * 128 + tl.arange(0, 128), result)


class PackedEmbedding(torch.nn.Module):
    """Read packed rows directly where the decoder runs."""

    def __init__(self, rows, bits, device):
        super().__init__()
        self.bits = bits
        self.num_embeddings = rows
        self.embedding_dim = 128
        self.register_buffer(
            "centroids", torch.tensor(levels(bits), device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "weight",
            torch.empty(
                (rows, 16),
                device=device,
                dtype=torch.int32 if bits == 4 else torch.int16,
            ),
        )
        self.register_buffer(
            "high",
            torch.empty(
                (rows, 16) if bits == 3 else (0,), device=device, dtype=torch.uint8
            ),
        )
        self.register_buffer(
            "scale", torch.empty(rows, device=device, dtype=torch.float16)
        )
        self.eval()

    def reference(self, ids):
        i = torch.arange(8, device=ids.device, dtype=torch.int32)
        low = self.weight[ids].int()[..., None]
        q = (low >> (i * (4 if self.bits == 4 else 2))) & (15 if self.bits == 4 else 3)
        if self.bits == 3:
            q |= ((self.high[ids].int()[..., None] >> i) & 1) << 2
        return (
            self.centroids[q.flatten(-2)] * self.scale[ids].float()[..., None]
        ).bfloat16()

    def forward(self, ids):
        if not (
            ids.numel() < 2**24
            and ids.device == self.weight.device
            and self.weight.device.index == torch.cuda.current_device()
            and ids.dtype == torch.int64
            and not self.training
            and self.weight.is_cuda
            and self.centroids.dtype == torch.float32
            and self.scale.dtype == torch.float16
        ):
            raise ValueError("Expected int64 n-gram indices on the packed table device")
        out = torch.empty((*ids.shape, 128), device=ids.device, dtype=torch.bfloat16)
        if ids.numel():
            _lookup[(ids.numel(),)](
                ids.contiguous(),
                self.weight,
                self.high,
                self.scale,
                self.centroids,
                out,
                self.num_embeddings,
                self.bits,
                num_warps=1,
            )
        return out


@torch.no_grad()
def pack_embedding(w, bits, device):
    if not (
        w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape[1] == 128
        and w.size(0) > 0
        and w.size(0) % 4 == 0
        and w.is_contiguous()
        and not w.is_neg()
    ):
        raise ValueError("Expected complete 128-channel BF16 table rows")
    table = PackedEmbedding(w.size(0), bits, device)
    fill(table, w, 0)
    return table


@torch.no_grad()
def fill(table, w, first):
    bits, device = table.bits, table.weight.device
    if not (
        w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape[1] == 128
        and w.size(0) % 4 == 0
        and w.is_contiguous()
        and not w.is_neg()
        and 0 <= first <= table.num_embeddings - w.size(0)
    ):
        raise ValueError("Invalid n-gram shard")
    values = table.centroids
    edges = (values[1:] + values[:-1]) * 0.5
    # Stream the CPU mapping in fixed-size chunks. All pack offsets are local.
    step = 2**18
    with torch.cuda.device(device):
        for start in range(0, w.size(0), step):
            sl = slice(start, start + step)
            x = w[sl] if w.device == device else w[sl].clone().to(device)
            if not x.abs().amax() <= 64:
                raise ValueError("Expected finite n-gram weights")
            sl = slice(first + start, first + start + x.size(0))
            _encode[(x.size(0) // 4,)](
                x,
                table.weight[sl],
                table.high[sl],
                table.scale[sl],
                values,
                edges,
                bits,
                4,
                num_warps=4,
            )


@cache
def qualify_embedding(device, bits):
    g = torch.Generator(device=device).manual_seed(998)
    w = torch.randn(2052, 128, device=device, dtype=torch.bfloat16, generator=g)
    w[0].zero_()
    table = pack_embedding(w, bits, device)
    ids = torch.arange(2052, device=device)
    if not torch.equal(
        table(ids).view(torch.int16), table.reference(ids).view(torch.int16)
    ):
        raise RuntimeError("N-gram lookup failed its bitwise preflight check")
    return True
