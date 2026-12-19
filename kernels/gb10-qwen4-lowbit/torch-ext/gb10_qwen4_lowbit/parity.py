"""Parity-constrained residual signs on top of frozen cyclic W2/W3 weights.

E4 stores three free signs per four coefficients. H16 stores eleven per
sixteen and moves the gain/basis byte into the vacated eight bits. Both
use all the terms of a 32-dimensional Walsh transform during decoding.
"""

from functools import cache

import torch

from . import checks, front
from . import refine as ref

DATA = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
SCHEMES = ("e4", "h16")


def _word(index):
    """Extend eleven data bits by positional checks and overall parity."""
    value = sum(((index >> j) & 1) << i for j, i in enumerate(DATA))
    for check in (1, 2, 4, 8):
        if sum((value >> i) & 1 for i in DATA if i & check) & 1:
            value |= 1 << check
    return value | (value.bit_count() & 1)


@cache
def _book(device):
    # A single process-wide 4096-byte table for all H16 experts.
    return torch.tensor(
        [_word(i) for i in range(2048)], device=device, dtype=torch.int32
    ).short()


def _functions(device):
    if not checks.supported(device):
        raise RuntimeError("Use the pinned GB10 environment for sign coding")
    from cuda.bindings import driver as cu

    status, context = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(context):
        raise RuntimeError("No current CUDA context")
    return front._functions(int(context), device.index)[1]


@torch.no_grad()
def match_h16(projection):
    """Nearest legal signs under sequential FP32 disagreement costs."""
    if (
        not projection.is_cuda
        or projection.dtype != torch.float32
        or projection.ndim != 2
        or projection.shape[1] != 16
        or not 0 < projection.numel() < 2**31
        or projection.numel() % 64
        or not projection.is_contiguous()
        or projection.is_neg()
        or projection.data_ptr() % 4
    ):
        raise ValueError("Expected four contiguous 16-wide sign groups per block")
    fn = _functions(projection.device)["match_h16"]
    result = projection.new_empty((len(projection),), dtype=torch.int16)
    front._launch(fn, projection.numel() // 64, 128, projection, result)
    return result


def _match(x, scheme):
    if scheme == "e4":
        v = x.reshape(-1, 4)
        signs = (v >= 0).float() * 2 - 1
        # If parity is odd, flipping the weakest term has least cost.
        weakest = v.abs().argmin(1, keepdim=True)
        return (
            signs
            * torch.ones_like(v).scatter_(1, weakest, signs.prod(-1, keepdim=True))
        ).view_as(x)
    words = match_h16(x.reshape(-1, 16).contiguous())
    j = torch.arange(16, device=x.device, dtype=torch.int32)
    return (1 - 2 * ((words[:, None].int() >> j) & 1)).float().view_as(x)


def _pack(signs, tag, scheme):
    """signs is bool with True for a negative value."""
    s = signs.view(-1, 32).int()
    dev = s.device
    if scheme == "e4":
        j = torch.arange(24, dtype=torch.int32, device=dev)
        words = (s.view(-1, 8, 4)[..., :3].reshape(-1, 24) << j).sum(
            -1, dtype=torch.int32
        )
        return ref._pack24(words.view(-1, 4)), tag
    idx = torch.tensor(DATA, dtype=torch.int64, device=dev)
    j = torch.arange(11, dtype=torch.int32, device=dev)
    pair = (s.view(-1, 16)[:, idx] << j).sum(-1, dtype=torch.int32).view(-1, 2)
    v = (pair[:, 0] | (pair[:, 1] << 11)).view(-1, 4)
    a, b, c, d = v.unbind(-1)
    packed = torch.stack(
        (
            a | (d << 22),
            b | ((d >> 10) << 22),
            c | ((d >> 20) << 22) | (tag.flatten().int() << 24),
        ),
        1,
    )
    return packed, tag.new_empty((0,))


def _unpack(code, scheme):
    if scheme == "e4":
        words = ref._unpack24(code)
        j = torch.arange(8, dtype=torch.int32, device=code.device)
        x = (words[..., None] >> (3 * j)) & 7
        parity = (x ^ (x >> 1) ^ (x >> 2)) & 1
        return ((x | (parity << 3)) << (4 * j)).sum(-1, dtype=torch.int32)
    a, b, c = code.unbind(-1)
    d = ((a >> 22) & 1023) | (((b >> 22) & 1023) << 10) | (((c >> 22) & 3) << 20)
    words = torch.stack((a, b, c, d), -1)
    book = _book(code.device)
    return (book[words & 2047].int() & 0xFFFF) | (
        book[(words >> 11) & 2047].int() << 16
    )


class Coded(torch.nn.Module):
    """A portable signed base and its packed parity residuals."""

    def __init__(self, base, code, tag, scheme):
        super().__init__()
        self.base = base
        self.register_buffer("code", code)
        self.register_buffer("tag", tag)
        self.scheme = scheme
        self._check()

    @classmethod
    def empty(cls, base, scheme):
        n, m, k = ref._check_base(base)
        dev = base.low.device
        code = torch.empty(n, m, k // 128, 3, dtype=torch.int32, device=dev)
        tag = torch.empty(
            (n, m, k // 128) if scheme == "e4" else (0,), dtype=torch.uint8, device=dev
        )
        return cls(base, code, tag, scheme)

    fragment_words = False
    h16_table = False
    h16_shared = False
    trellis = True
    cyclic = True
    group = 128

    @property
    def shape(self):
        return self.base.shape

    @property
    def bits(self):
        return self.base.bits

    @property
    def low(self):
        return self.base.low

    @property
    def scale(self):
        return self.base.scale

    def projection_args(self):
        # Reuse the generic grouped and batched drivers. A pair and a
        # triple pass the additional pointers to only this specialization.
        self._check()
        w = self.base
        if self.scheme == "e4":
            # A byte load in the input graph can change the K grouping
            # of dot operands (kWidth=4). Fetch whole aligned words.
            if not self.tag.is_meta and self.tag.data_ptr() % 4:
                raise ValueError("Unaligned parity tags")
            side = self.tag.view(torch.int32)
        else:
            side = _book(w.low.device)
        return (
            w.low.view(torch.int32) if self.fragment_words else w.low,
            w.high.view(torch.int32) if self.fragment_words else w.high,
            (w.scale, self.code),
            (w.bias.view(torch.int32), side, ref._diagonals(w.low.device)),
            w.column,
        )

    def _check(self):
        n, m, k = ref._check_base(self.base, fragments=self.fragment_words)
        if type(self.h16_table) is not bool or (
            self.h16_table and not self.fragment_words
        ):
            raise ValueError("The H16 table requires the Rust fragment layout")
        if type(self.h16_shared) is not bool or (
            self.h16_shared and (not self.fragment_words or self.h16_table)
        ):
            raise ValueError(
                "Shared H16 requires fragments and the compact sign dictionary"
            )
        if type(self.fragment_words) is not bool or (
            self.fragment_words
            and (
                self.scheme != "h16"
                or self.bits != 3
                or (m, k) not in ((1024, 2048), (2048, 512))
                or not self.low.is_cuda
                or self.low.data_ptr() % 4
                or self.base.high.data_ptr() % 4
            )
        ):
            raise ValueError("Unexpected H16 fragment layout")
        if type(self.scheme) is not str or self.scheme not in SCHEMES:
            raise ValueError("Expected e4 or h16 sign coding")
        device = self.base.low.device
        ref._tensor(self.code, (n, m, k // 128, 3), torch.int32, device, 4)
        ref._tensor(
            self.tag,
            (n, m, k // 128) if self.scheme == "e4" else (0,),
            torch.uint8,
            device,
            1,
        )
        return n, m, k

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def components(self, sl=slice(None)):
        tag = (
            self.tag[sl].int()
            if self.scheme == "e4"
            else (self.code[sl, ..., 2] >> 24) & 255
        )
        mode = tag & 15
        scale = self.base.scale[sl].float().abs() * ref._step(self.base.bits)
        return mode, scale * torch.where(mode == 0, 8, 1) * (tag >> 4).float()

    @torch.no_grad()
    def reference(self, start=0, end=None):
        n, m, k = self._check()
        start, end, _ = slice(start, end).indices(n)
        device = self.base.low.device
        out = torch.empty(
            (max(0, end - start), m, k), device=device, dtype=torch.bfloat16
        )
        for i in range(start, end, 2):
            stop = min(i + 2, end)
            sl = slice(i, stop)
            raw = self.base.reference(i, stop).float().view(-1, m, k // 128, 128)
            mode, gain = self.components(sl)
            signs = _unpack(self.code[sl], self.scheme)
            factor = ref._inverse(signs, mode).view_as(raw)
            col = self.base.column[sl].float().view(-1, 1, k // 128, 128)
            delta = gain[..., None] * (factor * col)
            value = torch.where(gain[..., None] == 0, raw, raw + delta)
            out[i - start : stop - start].copy_(value.flatten(-2))
        return out

    @torch.no_grad()
    def restore(self):
        n, m, k = self._check()
        if self.fragment_words:
            from . import kernels

            return kernels.unpack(self)
        w = self.base
        device = w.low.device
        part = "up" if k == 2048 else "down"
        fn = _functions(device)[f"recover{w.bits}{self.scheme}_{part}"]
        side = self.tag if self.scheme == "e4" else _book(device)
        out = torch.empty(w.shape, dtype=torch.bfloat16, device=device)
        front._launch(
            fn,
            m * k // 1024,
            128,
            w.low,
            w.high,
            w.scale,
            w.column,
            w.bias,
            self.code,
            side,
            out,
            rows=n,
        )
        return out


def _fit(x, base, col, prior, bases, scale, bits, scheme, adjust):
    target = x - base
    source = (target / col).view(-1, 32)
    best = ref._cost(target, prior)
    left = (target * prior).view(-1, 128)
    tag = torch.zeros_like(best, dtype=torch.uint8)
    winner = torch.zeros((best.numel(), 128), device=x.device, dtype=torch.bool)
    step = scale.float().abs().flatten() * ref._step(bits)
    if adjust:
        norm = (prior * col).square().view(len(x), 1, -1, 32).sum(-1, keepdim=True)
        norm = norm.expand(-1, x.shape[1], -1, -1).reshape(-1, 1)
        grad = col * prior.square()
    for mode, r in enumerate(bases):
        signs = _match(source @ r, scheme)
        unit = step * 8 if mode == 0 else step
        for turn in range(2 if adjust and mode else 1):
            factor = (signs @ r.T).view_as(x) * col
            right = (factor * prior).view(-1, 128)
            ideal = (left * right).sum(-1) / right.square().sum(-1).clamp_min(1e-30)
            index = (ideal / unit.clamp_min(1e-30)).round().clamp(0, 15)
            gain = unit * index
            y = (
                (base + (gain[:, None] * factor.view(-1, 128)).view_as(x))
                .bfloat16()
                .float()
            )
            err = ref._cost(x - y, prior)
            commit = (err < best) & (gain > 0)
            tag = torch.where(commit, (index.byte() << 4) | mode, tag)
            winner = torch.where(commit[:, None], signs.view(-1, 128) < 0, winner)
            best = torch.where(commit, err, best)
            if adjust and mode and turn == 0:
                delta = ((x - y) * grad).view(-1, 32) @ r
                limit = norm * gain[:, None].expand(-1, 4).reshape(-1, 1)
                signs = _match(signs * limit + delta, scheme)
    return _pack(winner, tag, scheme)


@torch.no_grad()
def encode(weight, base, prior, *, scheme="h16", modes=16, adjust=True):
    """Use no activation traces. Commit only strict measured BF16 improvements."""
    n, m, k = ref._check_base(base)
    device = base.low.device
    ref._tensor(weight, (n, m, k), torch.bfloat16, device, 2)
    ref._tensor(prior, (n, k), torch.float32, device, 4)
    if (
        type(modes) is not int
        or not 1 <= modes <= 16
        or type(adjust) is not bool
        or type(scheme) is not str
        or scheme not in SCHEMES
        or not bool((weight.abs() <= 64).all())
        or not bool((prior.abs() <= 65536).all())
        or not bool(((base.column > 0) & base.column.isfinite()).all())
        or not bool(base.scale.isfinite().all())
        or not bool(base.bias.isfinite().all())
    ):
        raise ValueError("Unexpected parity code or conversion inputs")
    bases = ref._bases(device)[:modes]
    code = torch.empty(n, m, k // 128, 3, device=device, dtype=torch.int32)
    tag = torch.empty(
        (n, m, k // 128) if scheme == "e4" else (0,), device=device, dtype=torch.uint8
    )
    for start in range(0, n, 2):
        stop = min(n, start + 2)
        sl = slice(start, stop)
        raw = base.reference(start, stop).float()
        c, t = _fit(
            weight[sl].float(),
            raw,
            base.column[sl, None].float(),
            prior[sl, None],
            bases,
            base.scale[sl],
            base.bits,
            scheme,
            adjust,
        )
        code[sl].copy_(c.view_as(code[sl]))
        if tag.numel():
            tag[sl].copy_(t.view_as(tag[sl]))
    return Coded(base, code, tag, scheme)
