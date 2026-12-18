"""Greedy selection for the lossless 248320-by-2048 Qwen4 head.

The packed W5 × A8 or W4 × A8 product is used *only* for exclusion. Its maximum
among non-EOS rows supplies an admissible seed after exact rescoring.
Keep every row, including both stop tokens, whose upper bound can tie
that seed after BF16 conversion. Store the full-precision target's BF16
result for those rows. All others are represented by minus infinity in
the private argmax buffer. This buffer must never be returned as logits.

Rounding bounds, the supported arithmetic and a reproducible test against
the original serial projection are described in SCREENING.md.
"""

import torch
import triton
import triton.language as tl

from . import affine_head, checks, lanes
from .lanes import _final

_VOCAB = 248320
_GROUP = 128


@triton.jit
def _inputs(X, I, Scale, Work, G: tl.constexpr):
    group = tl.program_id(0)
    off = group * G + tl.arange(0, G)
    x = tl.load(X + off).to(tl.float32)
    ok = tl.abs(x) <= 4294967296.0
    u = tl.where(ok, x, 0.0)
    scale = tl.maximum(tl.max(tl.abs(u), 0) / 127.0, 1.0e-16)
    a = tl.minimum(127.0, tl.floor(tl.abs(u) / scale + 0.5))
    q = tl.where(u < 0, -a, a).to(tl.int32)
    r = u - q.to(tl.float32) * scale
    tl.store(Scale + group, scale)
    tl.store(I + off, q)
    tl.store(Work + group * 3, tl.sum(u * u, 0))
    tl.store(Work + group * 3 + 1, tl.sum(r * r, 0))
    tl.store(Work + group * 3 + 2, tl.min(ok.to(tl.int32), 0).to(tl.float32))


@triton.jit
def _lengths(Work, Norm, N: tl.constexpr):
    i = tl.program_id(0)
    col = (i * N + tl.arange(0, N)) * 3
    n = tl.sqrt(tl.sum(tl.load(Work + col), 0))
    r = tl.sqrt(tl.sum(tl.load(Work + col + 1), 0))
    ok = tl.min(tl.load(Work + col + 2), 0)
    tl.store(Norm + i * 2, n * 1.02 + 1.0e-16)
    tl.store(
        Norm + i * 2 + 1,
        tl.where(ok > 0, (r + 0.00005 * n) * 1.02 + 1.0e-16, float("inf")),
    )


@triton.jit
def _op(a0, a1, a2, a3, x, y, a, b, c, d):
    return tl.inline_asm_elementwise(
        """
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};
        """,
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        args=[a0, a1, a2, a3, x, y, a, b, c, d],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        pack=1,
        is_pure=True,
    )


@triton.jit
def _signed(word):
    # Each unsigned byte is at most 31. There is no carry between bytes.
    return ((word.to(tl.uint32) + 0x70707070) ^ 0x80808080).to(tl.int32)


@triton.jit
def _save(Out, Y, Bound, Norm, Bounds, slot, row, M: tl.constexpr, D: tl.constexpr):
    # Bounds: ||w||*eps + ||w-wq||, then ||wq||.
    n = tl.load(Norm + (slot % D) * 2)
    r = tl.load(Norm + (slot % D) * 2 + 1)
    a = tl.load(Bounds + row * 2)
    b = tl.load(Bounds + row * 2 + 1)
    err = n * a + r * b + 1.0e-10
    off = slot * M + row
    tl.store(Out + off, Y, mask=slot < D)
    tl.store(Bound + off, err, mask=slot < D)


@triton.jit
def _project(
    W,
    S,
    I,
    T,
    Norm,
    Bounds,
    Out,
    Bound,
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
            # Two k32 instructions share one plane of high bits.
            base = (tile * (K // 64) + pos // 2) * 160 + tid % 32
            h = tl.load(W + base + 128) >> (4 * (pos % 2))
            addr = base + 64 * (pos % 2)
            a0 = tl.load(W + addr)
            a1 = tl.load(W + addr + 32)
            w0 = _signed((a0 & 0x0F0F0F0F) | ((h << 4) & 0x10101010))
            w1 = _signed((a1 & 0x0F0F0F0F) | ((h << 3) & 0x10101010))
            w2 = _signed(((a0 >> 4) & 0x0F0F0F0F) | ((h << 2) & 0x10101010))
            w3 = _signed(((a1 >> 4) & 0x0F0F0F0F) | ((h << 1) & 0x10101010))
            o = slot * (K // 4) + pos * 8 + lane
            x = tl.load(I + o)
            y = tl.load(I + o + 4)
            a, b, c, d = _op(w0, w1, w2, w3, x, y, a, b, c, d)
        addr = (tile * (K // G) + j) * 16 + r
        w0 = tl.load(S + addr)
        w1 = tl.load(S + addr + 8)
        loc = (lane * 2 % D) * (K // G) + j
        sx = tl.load(T + loc)
        f0 += a.to(tl.float32) * (w0 * sx)
        f2 += c.to(tl.float32) * (w1 * sx)
        if D > 1:
            loc2 = ((lane * 2 + 1) % D) * (K // G) + j
            sy = tl.load(T + loc2)
            f1 += b.to(tl.float32) * (w0 * sy)
            f3 += d.to(tl.float32) * (w1 * sy)
    _save(Out, f0, Bound, Norm, Bounds, lane * 2, row, M, D)
    _save(Out, f2, Bound, Norm, Bounds, lane * 2, row + 8, M, D)
    if D > 1:
        _save(Out, f1, Bound, Norm, Bounds, lane * 2 + 1, row, M, D)
        _save(Out, f3, Bound, Norm, Bounds, lane * 2 + 1, row + 8, M, D)


@triton.jit
def _rerank(X, I, Count, Lo, W, Tags, Side, Out, M: tl.constexpr, SEED: tl.constexpr):
    pid = tl.program_id(0)
    if SEED:
        n = tl.num_programs(0)
    else:
        n = tl.load(Count)
    col = tl.arange(0, 16)
    for i in range(pid, n, tl.num_programs(0)):
        entry = tl.load(I + i).to(tl.int32)
        if SEED:
            slot = i
            row = entry
        else:
            slot = entry // M
            row = entry % M
        s = tl.full((16,), 0.0, tl.float32)
        for step in range(16):
            block = (row // 16) * 256 + step * 16 + row % 16
            tag = tl.load(Tags + block)
            nibbles = tl.load(W + block * 16 + col)
            for j in tl.static_range(2):
                low = tl.load(
                    Lo + (block // 16 * 2 + j) * 256 + (block % 16) * 16 + col
                )
                lit = tl.load(
                    Side + (-1 - tag) * 32 + j * 16 + col, mask=tag < 0, other=0
                )
                high = nibbles >> (16 * j)
                high = ((high & 0xFF00) << 8) | (high & 0xFF)
                high = (high & 0x000F000F) | ((high & 0x00F000F0) << 4)
                raw = (tag * 0x01010101 + (high & 0x07070707)) | (
                    (high & 0x08080808) << 4
                )
                h = tl.where(tag < 0, lit, raw)
                for k in tl.static_range(4):
                    bits = (((low >> (8 * k)) & 255) | ((h >> (8 * k)) << 8)).to(
                        tl.uint16
                    )
                    wt = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    val = tl.load(
                        X + slot * 2048 + step * 128 + (j * 4 + k) * 16 + col
                    ).to(tl.float32)
                    s += wt * val
        score = _final(tl.reshape(s, (1, 16)), 1)
        idx = tl.arange(0, 1)
        if SEED:
            tl.store(Out + i + idx, score)
        else:
            tl.store(Out + entry + idx, score)


@triton.jit
def _gather(Est, Bound, Threshold, Idx, Count, M: tl.constexpr, B: tl.constexpr):
    start = tl.program_id(0) * B
    off = start + tl.arange(0, B)
    target = tl.load(Threshold + start // M)
    upper = (tl.load(Est + off) + tl.load(Bound + off)).to(tl.bfloat16)
    keep = ~(upper < target)
    live = keep.to(tl.int32)
    num = tl.sum(live, 0)
    if num > 0:
        base = tl.atomic_add(Count, num)
        idx = base + tl.cumsum(live, 0) - 1
        tl.store(Idx + idx, off, mask=keep)


def _codes(v):
    """Fit scales using only the rows, including ties and all-zero groups."""
    v = v.view(-1, _GROUP)
    scale = (v.abs().amax(-1, keepdim=True) / 15).clamp_min(1.0e-16)
    codes = (v / scale).round().clamp(-15, 15)
    best = (v - codes * scale).square().sum(-1, keepdim=True)
    # Search two starting points. Correctness is independent of their quality.
    for start in (scale, scale * 0.84):
        current = start
        for _ in range(3):
            trial = (v / current).round().clamp(-15, 15)
            current = (
                (v * trial).sum(-1, keepdim=True)
                / trial.square().sum(-1, keepdim=True).clamp_min(1)
            ).clamp_min(1.0e-16)
            error = (v - trial * current).square().sum(-1, keepdim=True)
            use = error < best
            scale = torch.where(use, current, scale)
            codes = torch.where(use, trial, codes)
            best = torch.minimum(best, error)
    return codes, scale


def _store(codes):
    # Put each byte in warp-consumption order. The two low nibbles
    # are independent. One extra byte holds the high bits of eight codes.
    x = (
        codes.to(torch.int8)
        .view(-1, 2, 8, 64, 2, 4, 4)
        .permute(0, 3, 4, 1, 2, 5, 6)
        .contiguous()
        .view(-1, 4, 128)
        + 16
    )
    lo = (x[:, :2] & 15) | (x[:, 2:] << 4)
    planes = (x >> 4).view(-1, 8, 128)
    shifts = torch.arange(8, dtype=torch.int8, device=codes.device)
    hi = (planes << shifts[None, :, None]).sum(1, dtype=torch.int32).to(torch.int8)
    return (
        torch.cat((lo.reshape(-1, 4, 128), hi[:, None]), 1).flatten().view(torch.int32)
    )


def _bounds(values, codes, scale):
    # Use the exact FP32 scales in the stored estimate. A code times
    # that scale is exactly representable in double precision.
    w = values.double().view(-1, 2048)
    q = (codes.double() * scale.double()).view(-1, 2048)
    norm = torch.linalg.vector_norm
    a = norm(w - q, dim=1) + 5e-5 * norm(w, dim=1)
    b = norm(q, dim=1)
    return (torch.stack((a, b), 1) * 1.001 + 1e-15).float()


def _panels(rows):
    """Read the W4 index once per large panel. Keep <=8-row tails exact."""
    if type(rows) is not int or not 1 <= rows <= 128:
        raise ValueError("Expected 1..128 consecutive output positions")
    sizes = []
    for size in (32, 16, 8):
        blocks, rows = divmod(rows, size)
        sizes += [size] * blocks
    if rows:
        sizes.append(rows)
    return tuple(sizes)


def _check_filter(index, x, values):
    # The entire error test has to agree, even for rows that do not win.
    for part, score, limit in zip(
        x.split(8), values[0].split(8), values[1].split(8), strict=True
    ):
        gold, bound = index.filter(part)
        if not torch.equal(
            score.view(torch.int32), gold.view(torch.int32)
        ) or not torch.equal(limit.view(torch.int32), bound.view(torch.int32)):
            raise RuntimeError("Wide W4 projection changed a score or error bound")


class Index:
    """Private screening index tied to one immutable target projection."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, w, *, gain=None):
        self.affine = w.bits == 4
        self._source = None
        if self.affine:
            self._source = affine_head.stamp(w)
            if gain is None or not checks.supported(w.low.device):
                raise ValueError(
                    "Use the grouped 4-bit index on GB10 with an affine W4 head"
                )
        elif (
            w.bits != 12
            or tuple(w.shape) != (97, 2560, 2048)
            or not getattr(w, "lane_words", False)
            or not w.low.is_cuda
        ):
            raise ValueError("Expected the GB10 interleaved lossless output projection")
        self.w = w
        raw = lanes.restore(w).view(-1, 2048)
        if not bool((raw.abs() <= 65536).all()):
            raise ValueError("Expected bounded finite BF16 output weights")
        self.order = None
        if gain is not None:
            from . import grouped_head

            self.order = grouped_head.permutation(gain, raw.device)
        codes, scales, norms = [], [], []
        for block in raw.split(4096):
            if self.order is not None:
                words, factors, lengths = grouped_head.pack(block, self.order)
                codes.append(words)
                scales.append(factors)
                norms.append(lengths)
                continue
            v = block.float()
            q, s = _codes(v)
            codes.append(_store(q))
            norms.append(_bounds(v, q, s))
            scales.append(
                s.view(-1, 16, 2048 // _GROUP).transpose(1, 2).contiguous().view(-1)
            )
        self.words = torch.cat(codes)
        self.scales = torch.cat(scales)
        self.norms = torch.cat(norms)
        self.ptrs = (
            None
            if self.affine
            else (
                w.low.view(torch.int32),
                w.high,
                w.tags,
                w.literals.view(torch.int32),
            )
        )

    def fresh(self):
        if not self.affine:
            return True
        try:
            return self._source == affine_head.stamp(self.w)
        except (ValueError, AttributeError, TypeError, RuntimeError):
            return False

    def tensors(self):
        items = self.words, self.scales, self.norms
        return items if self.order is None else (*items, self.order)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.tensors())

    def filter(self, x, *, wide=None):
        k = 2048
        if not (
            x.shape[-1] == k
            and x.dtype == torch.bfloat16
            and x.device == self.words.device
            and x.is_contiguous()
            and not x.is_neg()
            and (
                1 <= x.numel() // k <= 8
                if wide is None
                else self.order is not None and x.numel() // k in (16, 32)
            )
        ):
            raise ValueError(
                "Expected one to eight consecutive GB10 head inputs, or 16/32 with the Rust W4 index"
            )
        if self.order is not None:
            from . import grouped_head

            return grouped_head.estimate(self, x, wide=wide)
        r, stages = 1, 3
        d = x.numel() // k
        m, g = _VOCAB, _GROUP
        si = x.new_empty(d * k, dtype=torch.int8)
        scale = x.new_empty(d * (k // g), dtype=torch.float32)
        tmp = scale.new_empty(scale.numel(), 3)
        norm = scale.new_empty(d, 2)
        _inputs[(scale.numel(),)](
            x, si, scale, tmp, g, num_warps=2, enable_fp_fusion=False
        )
        _lengths[(d,)](tmp, norm, k // g, num_warps=1)
        est = norm.new_empty(d, m)
        bound = torch.empty_like(est)
        _project[(m // (r * 16),)](
            self.words,
            self.scales,
            si.view(torch.int32),
            scale,
            norm,
            self.norms,
            est,
            bound,
            m,
            k,
            g,
            d,
            r,
            num_warps=r,
            num_stages=stages,
            enable_fp_fusion=False,
        )
        return est, bound

    def masked(self, x, *, wide=None):
        m = _VOCAB
        est, bound = self.filter(x, wide=wide)
        d = est.size(0)
        # The seed must be legal even when both stop tokens are disabled.
        # Do not alter the two estimates used in the exclusion test.
        approx = est.clone()
        approx[:, 248044] = -torch.inf
        approx[:, 248046] = -torch.inf
        ids = approx.argmax(-1)
        if self.affine:
            threshold = affine_head._project(self, x, ids)
        else:
            threshold = x.new_empty(d)
            _rerank[(d,)](x, ids, None, *self.ptrs, threshold, m, True, num_warps=1)
        # One slot per possible score. The all-zero and out-of-domain
        # cases may keep everything. No cap or overflow truncation.
        idx = est.new_empty(est.numel(), dtype=torch.int32)
        count = est.new_zeros((), dtype=torch.int32)
        _gather[(est.numel() // 512,)](
            est,
            bound,
            threshold,
            idx,
            count,
            m,
            512,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if self.affine:
            result = affine_head._project(self, x, idx, count)
        else:
            result = x.new_full((d, m), -torch.inf)
            _rerank[(2048,)](x, idx, count, *self.ptrs, result, m, False, num_warps=1)
        return result.view(*x.shape[:-1], m), count


class Screen:
    """Separate CUDA graph per verifier width. Prepare with synthetic data only."""

    def __init__(self, w, *, gain=None, native=False):
        if type(native) is not bool:
            raise ValueError("Choose native screening with a boolean")
        if native:
            from .native_head import NativeIndex

            self.index = NativeIndex(w)
        else:
            self.index = Index(w, gain=gain)
        self.graphs = {}
        self.projected = 0
        self.wide_projected = 0
        self._stamp = self.signature()

    def signature(self):
        return tuple(
            (id(t), t.data_ptr(), t.device, t.dtype, t.shape, t._version)
            for t in self.index.tensors()
        )

    def ready(self):
        return self.index.fresh() and self.signature() == self._stamp

    def panels(self, sample, binding):
        if binding is None or self.index.order is None or not self.ready():
            raise ValueError("Use an active GB10 Rust binding and a frozen W4 screen")
        sizes = _panels(sample.size(0))
        for part in sample.split(sizes):
            d = part.size(0)
            if d not in self.graphs:
                self.prepare(part, wide=binding if d > 8 else None)
        return sizes

    def prepare(self, sample, *, wide=None):
        if torch.cuda.is_current_stream_capturing() or not self.ready():
            raise RuntimeError("Expected a fresh index outside graph capture")
        width = sample.size(0)
        if width in self.graphs:
            raise RuntimeError("Duplicate head graph")
        src = sample.clone()
        stream = torch.cuda.Stream(device=src.device)
        outer = torch.cuda.current_stream(src.device)
        stream.wait_stream(outer)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.index.masked(src, wide=wide)
        outer.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        mark = checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                out, n = self.index.masked(src, wide=wide)
        finally:
            checks._CAPTURING.reset(mark)
        for x in (sample, sample.flip(-1), torch.zeros_like(sample)):
            src.copy_(x)
            graph.replay()
            if wide is not None:
                _check_filter(self.index, x, self.index.filter(x, wide=wide))
                ref = torch.cat([lanes.gemv(t, self.index.w) for t in x.split(8)])
            else:
                ref = lanes.gemv(x, self.index.w)
            selected = out.isfinite()
            if not (
                int(n) == int(selected.sum())
                and torch.equal(
                    out[selected].view(torch.int16), ref[selected].view(torch.int16)
                )
            ):
                raise RuntimeError("Synthetic greedy head failed a BF16 bit check")
            actual, control = out.float(), ref.float()
            for fixed in (False, True):
                if fixed:
                    actual[..., [248044, 248046]] = -torch.inf
                    control[..., [248044, 248046]] = -torch.inf
                if not torch.equal(actual.argmax(-1), control.argmax(-1)):
                    raise RuntimeError(
                        "Synthetic greedy head changed the first maximum"
                    )
        self.graphs[width] = (graph, src, out, n)

    def select(self, x):
        if self.index.affine and not self.ready():
            raise RuntimeError("Affine output projection has changed")
        graph, src, out, _ = self.graphs[x.size(0)]
        if (
            tuple(x.shape) != tuple(src.shape)
            or x.dtype != src.dtype
            or x.device != src.device
        ):
            raise ValueError("Unexpected output projection shape")
        src.copy_(x)
        self.projected += x.size(0)
        if x.size(0) > 8:
            self.wide_projected += x.size(0)
        graph.replay()
        return out
