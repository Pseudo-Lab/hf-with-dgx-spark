"""Calibration-free residual signs on top of a cyclic W2 or W3 expert.

Four independent 32-sign words share a basis choice and a magnitude per
128 input columns. Identity is always available. The auxiliary FP16 word
uses the sign and lowest three mantissa bits for the basis ID. Decoding
uses three words and an 8-bit scale/basis tag in trimmed mode. It
never needs the original weight, the importance weights or the fit data.
"""

from functools import cache

import torch

from . import checks, front, trellis

# Identity first. Subsequent signed Walsh bases are fixed by the format.
MASKS = (
    0x00000000,
    0x74D95EC9,
    0xDBAA4FB2,
    0x9449047E,
    0x04E0B4B1,
    0xA8D89E4C,
    0x1C72B81F,
    0x04EF65E1,
    0x6AD93A23,
    0x2B242A52,
    0x34B1B48D,
    0xAC9B2B1A,
    0x85D5BD7E,
    0x9D3CF5CC,
    0xED16018D,
    0x0D2B2223,
)


def _check_base(base, *, fragments=False):
    if (
        type(base) is not trellis.Expert
        or not base.cyclic
        or type(base.bits) is not int
        or base.bits not in (2, 3)
        or base.group != 128
        or getattr(base, "fragment_words", False) is not fragments
        or len(base.shape) != 3
        or any(type(d) is not int or d <= 0 for d in base.shape)
    ):
        raise ValueError(
            "Expected ordinary cyclic W2/W3 experts with 128 columns per scale"
        )
    n, m, k = base.shape
    if n > 256 or m % 16 or k not in (512, 2048) or n * m * k >= 2**31:
        raise ValueError("Unexpected expert dimensions")
    where = base.low.device
    for t, shape, dtype, alignment in (
        (base.low, (n, m, k // 8), torch.int16, 2),
        (base.high, (n, m, k // 16) if base.bits == 3 else (0,), torch.int16, 2),
        (base.scale, (n, m, k // 128), torch.float16, 2),
        (base.column, (n, k), torch.float16, 16),
        (base.bias, (16 << (2 * base.bits), 2), torch.float16, 4),
    ):
        _tensor(t, shape, dtype, where, alignment)
    return n, m, k


def _tensor(t, shape, dtype, where, alignment):
    if (
        not isinstance(t, torch.Tensor)
        or t.device != where
        or t.layout != torch.strided
        or t.dtype != dtype
        or t.shape != shape
        or t.is_neg()
        or not t.is_contiguous()
        or (not t.is_meta and t.data_ptr() % alignment)
    ):
        raise ValueError(
            "Wrong residual buffer shape, type, layout, device or alignment"
        )


def _metadata(s, mode):
    # Quantize to a nonnegative half with its three low mantissa bits
    # cleared. The valid magnitudes stay finite after this rounding.
    mag = (s.clamp(0, 8192).half().view(torch.int16) + 4) & 0x7FF8
    tag = (mag | (mode & 7) | ((mode & 8) << 12)).to(torch.int16)
    return tag, mag.view(torch.float16).float()


def components(tag):
    mode = (tag.int() & 7) | ((tag.int() >> 12) & 8)
    gain = (tag & 0x7FF8).view(torch.float16).float()
    return mode, gain


def _pack24(code):
    """Store four contiguous 24-bit payloads in three 32-bit words."""
    j = torch.arange(3, dtype=torch.int32, device=code.device)
    upper = (code[..., 3:] >> (8 * j)) & 255
    return (code[..., :3] & 0xFFFFFF) | (upper << 24)


def _unpack24(packed):
    j = torch.arange(3, dtype=torch.int32, device=packed.device)
    last = (((packed >> 24) & 255) << (8 * j)).sum(-1, keepdim=True, dtype=torch.int32)
    return torch.cat((packed & 0xFFFFFF, last), -1)


def _step(bits):
    return 1 / (512 if bits == 3 else 256)


def _inverse(code, mode, trim=False):
    """Reference butterfly transform. No packed parity masks or popcount."""
    device = code.device
    j = torch.arange(32, dtype=torch.int32, device=device)
    signs = (1 - 2 * ((code[..., None] >> j) & 1)).float()
    if trim:
        signs[..., 24:] = 0
    values = signs
    for step in (1, 2, 4, 8, 16):
        a, b = values.view(-1, 2, step).unbind(1)
        values = torch.stack((a + b, a - b), 1).view_as(signs)
    diag = torch.tensor(MASKS, dtype=torch.int64, device=device)[mode.long()]
    flips = 1 - 2 * ((diag[..., None] >> j) & 1).float()
    folded = torch.where(values == 0, 0.0, values * flips[..., None, :])
    return torch.where(mode[..., None, None] == 0, signs, folded)


@cache
def _diagonals(device):
    # Device constant for the Triton comparison, shared by all experts.
    return torch.tensor(MASKS, dtype=torch.int64, device=device).int()


class Refined(torch.nn.Module):
    """Own a packed base with 18 or 13 extra bytes per 128 weights."""

    def __init__(self, base, code, tag, *, trim=False):
        super().__init__()
        self.base = base
        self.trim = trim
        self.register_buffer("code", code)
        self.register_buffer("tag", tag)
        self._check()

    def _check(self):
        n, m, k = _check_base(self.base)
        if type(self.trim) is not bool:
            raise ValueError("Expected a boolean residual layout")
        words = k // 128 * (3 if self.trim else 4)
        dtype = torch.uint8 if self.trim else torch.int16
        _tensor(self.code, (n, m, words), torch.int32, self.base.low.device, 4)
        _tensor(
            self.tag,
            (n, m, k // 128),
            dtype,
            self.base.low.device,
            1 if self.trim else 2,
        )
        return n, m, k

    def components(self, sl=slice(None)):
        tag = self.tag[sl]
        if not self.trim:
            return components(tag)
        mode = tag.int() & 15
        step = self.base.scale[sl].float().abs() * _step(self.base.bits)
        gain = step * torch.where(mode == 0, 8, 1) * (tag >> 4).float()
        return mode, gain

    @property
    def diagonals(self):
        return _diagonals(self.base.low.device)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    @torch.no_grad()
    def reference(self, start=0, end=None):
        n, m, k = self._check()
        start, end, _ = slice(start, end).indices(n)
        device = self.base.low.device
        out = torch.empty(
            (max(0, end - start), m, k), device=device, dtype=torch.bfloat16
        )
        for i in range(start, end, 2):
            hi = min(i + 2, end)
            sl = slice(i, hi)
            raw = self.base.reference(i, hi).float().view(-1, m, k // 128, 128)
            mode, gain = self.components(sl)
            words = self.code[sl].view(-1, m, k // 128, 3 if self.trim else 4)
            code = _unpack24(words) if self.trim else words
            factor = _inverse(code, mode, self.trim).view_as(raw)
            col = self.base.column[sl].float().view(-1, 1, k // 128, 128)
            add = gain[..., None] * (factor * col)
            value = torch.where(gain[..., None] == 0, raw, raw + add)
            out[i - start : hi - start].copy_(value.flatten(-2))
        return out

    @torch.no_grad()
    def restore(self):
        """Use CUDA Rust and only the stored code, scale, column and lookup data."""
        n, m, k = self._check()
        w = self.base
        device = w.low.device
        if not checks.supported(device):
            raise RuntimeError("Use the pinned GB10 environment for residual decoding")
        from cuda.bindings import driver as cu

        status, context = cu.cuCtxGetCurrent()
        if status != cu.CUresult.CUDA_SUCCESS or not int(context):
            raise RuntimeError("No current CUDA context")
        _, entries = front._functions(int(context), device.index)
        part = "up" if k == 2048 else "down"
        out = torch.empty(w.shape, device=device, dtype=torch.bfloat16)
        flag = "t" if self.trim else ""
        front._launch(
            entries[f"recover{w.bits}{flag}_{part}"],
            m * k // 1024,
            128,
            w.low,
            w.high,
            w.scale,
            w.column,
            w.bias,
            self.code,
            self.tag,
            out,
            rows=n,
        )
        return out


def _bases(device):
    h = torch.tensor(
        [[1 - 2 * ((i & j).bit_count() & 1) for i in range(32)] for j in range(32)],
        device=device,
        dtype=torch.float32,
    )
    j = torch.arange(32, device=device)
    diag = 1 - 2 * ((torch.tensor(MASKS, device=device)[:, None] >> j) & 1)
    r = diag.float()[:, :, None] * h
    r[0] = torch.eye(32, device=device)
    return r


def _cost(x, p):
    return (x * p).square().view(-1, 128).sum(-1)


def _fit(x, base, col, prior, bases, weighted, scale, bits, trim, adjust):
    target = x - base
    best = _cost(target, prior)
    source = target * col * prior.square() if weighted else target / col
    left = (target * prior).view(-1, 128)
    tag = torch.zeros_like(best, dtype=torch.uint8 if trim else torch.int16)
    winner = torch.zeros((best.numel(), 128), device=x.device, dtype=torch.bool)
    # Test sign flips against the weighted squared length of each
    # Walsh column. Accept simultaneous flips only after decoding the
    # entire panel and checking the actual rounded objective.
    if adjust:
        diag_norm = (prior * col).square().view(len(x), 1, -1, 32).sum(-1, keepdim=True)
        diag_norm = diag_norm.expand(-1, x.shape[1], -1, -1).reshape(-1, 1)
        grad = col * prior.square()
    for mode, r in enumerate(bases):
        signs = (source.view(-1, 32) @ r >= 0).float() * 2 - 1
        if trim:
            signs[:, 24:] = 0
            step = scale.float().abs().flatten() * _step(bits) * (8 if mode == 0 else 1)
        for turn in range(2 if adjust and mode else 1):
            unit = (signs @ r.T).view_as(x) * col
            right = (unit * prior).view(-1, 128)
            s = (left * right).sum(-1) / right.square().sum(-1).clamp_min(1e-30)
            if trim:
                index = (s / step.clamp_min(1e-30)).round().clamp(0, 15)
                gain = step * index
                meta = (index.byte() << 4) | mode
            else:
                meta, gain = _metadata(s, mode)
            y = (
                (base + (gain[:, None] * unit.view(-1, 128)).view_as(x))
                .bfloat16()
                .float()
            )
            err = _cost(x - y, prior)
            commit = (err < best) & (gain > 0)
            tag = torch.where(commit, meta, tag)
            winner = torch.where(commit[:, None], signs.view(-1, 128) < 0, winner)
            best = torch.where(commit, err, best)
            if adjust and mode and turn == 0:
                delta = ((x - y) * grad).view(-1, 32) @ r
                limit = diag_norm * gain[:, None].expand(-1, 4).reshape(-1, 1)
                signs = torch.where(signs * delta < -limit, -signs, signs)
    j = torch.arange(32, device=x.device, dtype=torch.int32)
    code = (winner.view(-1, 32).int() << j).sum(-1, dtype=torch.int32)
    return _pack24(code.view(-1, 4)) if trim else code, tag


@torch.no_grad()
def refine(weight, base, prior, *, modes=16, weighted=False, trim=False, adjust=False):
    """Fit a retained base by strict weighted SSE improvement on each BF16 panel."""
    n, m, k = _check_base(base)
    device = base.low.device
    _tensor(weight, (n, m, k), torch.bfloat16, device, 2)
    _tensor(prior, (n, k), torch.float32, device, 4)
    if (
        type(modes) is not int
        or not 1 <= modes <= 16
        or type(weighted) is not bool
        or type(trim) is not bool
        or type(adjust) is not bool
        or not bool((weight.abs() <= 64).all())
        or not bool((prior.abs() <= 65536).all())
        or not bool(((base.column > 0) & base.column.isfinite()).all())
        or not bool(base.scale.isfinite().all())
        or not bool(base.bias.isfinite().all())
    ):
        raise ValueError("Expected finite bounded fit inputs and 1..16 residual modes")
    bases = _bases(device)[:modes]
    code = torch.empty(
        n, m, k // 128 * (3 if trim else 4), device=device, dtype=torch.int32
    )
    tag = torch.empty(
        n, m, k // 128, device=device, dtype=torch.uint8 if trim else torch.int16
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
            weighted,
            base.scale[sl],
            base.bits,
            trim,
            adjust,
        )
        code[sl].copy_(c.view_as(code[sl]))
        tag[sl].copy_(t.view_as(tag[sl]))
    return Refined(base, code, tag, trim=trim)
