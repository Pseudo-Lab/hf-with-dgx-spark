"""Two-bit draft vocabulary retrieval. Never use as a target projection.

Each lane owns sixteen 2-bit weights for one m16n8k32 product. A word
stores the complete input quadruples in different bit positions of the
same four bytes. Four masks supply four int8 operands directly. Groups
are symmetric, with values -3, -1, 1, 3. The common offset is removed
once per group from the integer accumulator using a precomputed sum.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _encode(X, Q, S, G: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    i = tl.arange(0, G)
    w = tl.load(X + row * K + group * G + i).to(tl.float32)
    mean = tl.sum(w * w, 0) / G
    step = tl.maximum(tl.sqrt(mean) * 0.5, 1e-12)
    for _ in tl.static_range(4):
        m = tl.where(tl.abs(w) >= 2.0 * step, 3.0, 1.0)
        step = tl.maximum(tl.sum(tl.abs(w) * m, 0) / tl.sum(m * m, 0), 1e-12)
    tl.store(S + (row // 16 * (K // G) + group) * 16 + row % 16, step)
    m = tl.where(tl.abs(w) >= 2.0 * step, 3, 2)
    code = tl.where(w >= 0, m, 3 - m)
    # Each store here describes one four-byte register operand.
    lane = tl.arange(0, 4)
    v = tl.sum(tl.reshape(code, (G // 4, 4)) << (8 * lane[None, :]), 1)
    t = tl.arange(0, G // 4)
    tile = (row // 16) * (K // 32) + group * (G // 32) + t // 8
    prefix = (row % 8) * 4 + t % 4
    tag = row % 16 // 8 + 2 * (t // 4 % 2)
    tl.store(Q + tile * 128 + tag * 32 + prefix, v)


@triton.jit
def _interleave(Q, W):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    p = i // 32 * 128 + i % 32
    a = tl.load(Q + p)
    b = tl.load(Q + p + 32)
    c = tl.load(Q + p + 64)
    d = tl.load(Q + p + 96)
    tl.store(W + i, a | (b << 2) | (c << 4) | (d << 6))


@triton.jit
def _inputs(X, Ints, Scale, Offset, G: tl.constexpr):
    group = tl.program_id(0)
    i = group * G + tl.arange(0, G)
    x = tl.load(X + i).to(tl.float32)
    step = tl.maximum(tl.max(tl.abs(x), 0) / 127.0, 1e-12)
    u = tl.minimum(127.0, tl.floor(tl.abs(x) / step + 0.5))
    q = tl.where(x >= 0, u, -u).to(tl.int32)
    tl.store(Ints + i, q)
    tl.store(Scale + group, step)
    tl.store(Offset + group, 3 * tl.sum(q, 0))


@triton.jit
def _op(word, x, y, a, b, c, d):
    return tl.inline_asm_elementwise(
        """
    {
      .reg .b32 wa,wb,wc,wd;
      and.b32 wa,$4,0x03030303;
      shr.u32 wb,$4,2;
      shr.u32 wc,$4,4;
      shr.u32 wd,$4,6;
      and.b32 wb,wb,0x03030303;
      and.b32 wc,wc,0x03030303;
      and.b32 wd,wd,0x03030303;
      mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
       {$0,$1,$2,$3},{wa,wb,wc,wd},{$5,$6},{$7,$8,$9,$10};
    }
    """,
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r",
        args=[word, x, y, a, b, c, d],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        pack=1,
        is_pure=True,
    )


@triton.jit
def _search(
    W,
    S,
    I,
    T,
    Offset,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    tid = tl.arange(0, R * 32)
    tile = tl.program_id(0) * R + tid // 32
    lane = tid % 4
    slot = (tid // 4) % 8 % D
    r = (tid // 4) % 8
    row = tile * 16 + r
    f0 = tl.full((R * 32,), 0.0, tl.float32)
    f1 = tl.full((R * 32,), 0.0, tl.float32)
    f2 = tl.full((R * 32,), 0.0, tl.float32)
    f3 = tl.full((R * 32,), 0.0, tl.float32)
    for j in range(K // G):
        a = tl.full((R * 32,), 0, tl.int32)
        b = tl.full((R * 32,), 0, tl.int32)
        c = tl.full((R * 32,), 0, tl.int32)
        d = tl.full((R * 32,), 0, tl.int32)
        for k in tl.static_range(G // 32):
            pos = j * (G // 32) + k
            w = tl.load(W + (tile * (K // 32) + pos) * 32 + tid % 32)
            o = slot * (K // 4) + pos * 8 + lane
            x = tl.load(I + o)
            y = tl.load(I + o + 4)
            a, b, c, d = _op(w, x, y, a, b, c, d)
        addr = (tile * (K // G) + j) * 16 + r
        w0 = tl.load(S + addr).to(tl.float32)
        w1 = tl.load(S + addr + 8).to(tl.float32)
        loc = (lane * 2 % D) * (K // G) + j
        sx = tl.load(T + loc)
        u = tl.load(Offset + loc)
        f0 += (2 * a - u).to(tl.float32) * (w0 * sx)
        f2 += (2 * c - u).to(tl.float32) * (w1 * sx)
        if D > 1:
            loc2 = ((lane * 2 + 1) % D) * (K // G) + j
            sy = tl.load(T + loc2)
            v = tl.load(Offset + loc2)
            f1 += (2 * b - v).to(tl.float32) * (w0 * sy)
            f3 += (2 * d - v).to(tl.float32) * (w1 * sy)
    off = lane * 2 * M + row
    tl.store(Out + off, f0, mask=lane * 2 < D)
    tl.store(Out + off + 8, f2, mask=lane * 2 < D)
    if D > 1:
        tl.store(Out + off + M, f1, mask=lane * 2 + 1 < D)
        tl.store(Out + off + 8 + M, f3, mask=lane * 2 + 1 < D)


class Rough(torch.nn.Module):
    def __init__(self, weight):
        group = 256
        super().__init__()
        m, k = weight.shape
        if not (
            m % 16 == 0
            and k == 2048
            and weight.is_contiguous()
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and not weight.is_neg()
        ):
            raise ValueError("Expected a consecutive draft vocabulary matrix")
        self.m = m
        self.k = k
        self.group = group
        self.register_buffer(
            "words", weight.new_empty((m * k // 16,), dtype=torch.int32)
        )
        self.register_buffer(
            "scales", weight.new_empty((m // 16, k // group, 16), dtype=torch.float16)
        )
        buf = weight.new_empty((m * k // 4,), dtype=torch.int32)
        _encode[(m, k // group)](
            weight, buf, self.scales, group, k, num_warps=1 if group <= 256 else 4
        )
        _interleave[(self.words.numel() // 256,)](buf, self.words, num_warps=2)
        self.eval()

    @property
    def nbytes(self):
        return self.words.nbytes + self.scales.nbytes

    def inputs(self, x):
        d = x.numel() // self.k
        shape = (d, self.k // self.group)
        ints = x.new_empty((d, self.k), dtype=torch.int8)
        sx = x.new_empty(shape, dtype=torch.float32)
        off = x.new_empty(shape, dtype=torch.int32)
        _inputs[(sx.numel(),)](x, ints, sx, off, self.group, num_warps=4)
        return ints, sx, off

    def project(self, x):
        r, stages = 1, 3
        if not (
            x.is_contiguous()
            and x.device == self.words.device
            and x.dtype == torch.bfloat16
            and not x.is_neg()
            and x.shape[-1] == self.k
            and 1 <= x.numel() // self.k <= 7
        ):
            raise ValueError("Invalid draft activation")
        d = x.numel() // self.k
        i, sx, off = self.inputs(x)
        out = x.new_empty((d, self.m))
        _search[(self.m // (r * 16),)](
            self.words,
            self.scales,
            i.view(torch.int32),
            sx,
            off,
            out,
            self.m,
            self.k,
            self.group,
            d,
            r,
            num_warps=r,
            num_stages=stages,
            enable_fp_fusion=False,
        )
        return out
