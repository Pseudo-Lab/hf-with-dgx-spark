"""Weight-only affine codes with one additional scale per input column.

For eight consecutive input channels the low plane is one little-endian
32-bit word (W4) or 16-bit word (W2, W3). W3 adds a byte containing bit 2
of each code. A group stores a step and an offset plus a column
factor shared across rows. The compact alternative stores 8-bit steps and
midpoints, with FP16 units per row. Column factors always use FP16.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _code(x, scale, bias, LIMIT: tl.constexpr):
    inv = 1.0 / tl.where(scale == 0, 1.0, scale)
    return tl.floor(tl.minimum(tl.maximum((x - bias) * inv, 0.0), LIMIT) + 0.5)


@triton.jit
def _fit(
    Weight,
    Column,
    Prior,
    Low,
    High,
    Scale,
    Bias,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    STEPS: tl.constexpr,
    STARTS: tl.constexpr,
    R: tl.constexpr,
):
    # R independent row-groups per program. The column scale is constant
    # over the output channels of a single expert.
    group = tl.program_id(0) * R + tl.arange(0, R)
    offset = group[:, None] * G + tl.arange(0, G)[None, :]
    w = tl.load(Weight + offset).to(tl.float32)
    c = tl.load(Column + offset // (M * K) * K + offset % K).to(tl.float32)
    z = w / c
    low = tl.min(z, 1)
    high = tl.max(z, 1)
    LIMIT: tl.constexpr = (1 << B) - 1
    step = (high - low) / LIMIT
    # Weighted least squares in the normalized domain is least squares
    # in the original coordinates. Retain the best actual rounded grid.
    # Prior holds input standard deviations derived from the preceding
    # weights. Scale the residual objective, never the stored coordinates.
    wc_input = w
    wc_column = c
    if Prior is not None:
        magnitude = tl.load(Prior + offset // (M * K) * K + offset % K)
        wc_input = w * magnitude
        wc_column = c * magnitude
    mass = tl.sum(wc_column * wc_column, 1)
    wc = tl.sum(wc_input * wc_column, 1)
    best_err = tl.full((R,), float("inf"), tl.float32)
    best_s = tl.full((R,), 0.0, tl.float32)
    best_b = tl.full((R,), 0.0, tl.float32)
    for trial in range(STARTS):
        ratio = 1.0 - 0.2 * trial
        scale = step * ratio
        bias = low + (high - low) * (0.5 * (1.0 - ratio))
        for j in range(STEPS + 1):
            s = scale.to(tl.float16).to(tl.float32)
            b = bias.to(tl.float16).to(tl.float32)
            q = _code(z, s[:, None], b[:, None], LIMIT)
            recon = ((q * s[:, None] + b[:, None]) * c).to(tl.bfloat16).to(tl.float32)
            delta = w - recon
            if Prior is not None:
                delta = delta * magnitude
            loss = tl.sum(delta * delta, 1)
            keep = loss < best_err
            best_s = tl.where(keep, s, best_s)
            best_b = tl.where(keep, b, best_b)
            best_err = tl.minimum(best_err, loss)
            cq = wc_column * q
            cq1 = tl.sum(cq * wc_column, 1)
            cq2 = tl.sum(cq * cq, 1)
            cross = tl.sum(cq * wc_input, 1)
            denom = mass * cq2 - cq1 * cq1
            slope = (mass * cross - cq1 * wc) / tl.maximum(denom, 1.0e-30)
            ok = (denom > 1.0e-6 * mass * cq2) & (slope > 0)
            scale = tl.where(ok, slope, s)
            bias = tl.where(ok, (wc - slope * cq1) / mass, b)
    tl.store(Scale + group, best_s)
    tl.store(Bias + group, best_b)
    q = _code(z, best_s[:, None], best_b[:, None], LIMIT).to(tl.int32)
    q8 = tl.reshape(q, (R * G // 8, 8))
    word = tl.program_id(0) * (R * G // 8) + tl.arange(0, R * G // 8)
    lane = tl.arange(0, 8)
    if B == 4:
        tl.store(Low + word, tl.sum(q8 << (4 * lane[None, :]), 1))
    else:
        tl.store(Low + word, tl.sum((q8 & 3) << (2 * lane[None, :]), 1))
        if B == 3:
            tl.store(High + word, tl.sum((q8 >> 2) << lane[None, :], 1))


def _columns(w, group, iterations):
    n, m, k = w.shape
    if iterations == 0:
        return torch.ones((n, k), device=w.device, dtype=torch.float16)
    # Alternating row-group and column standard deviations. A final row
    # multiplier is redundant with the affine grid fitted per row-group.
    x = w.float()
    col = torch.std(x, dim=1, correction=0)
    col = torch.where(col > 0, col, 1.0)
    for _ in range(iterations - 1):
        tile = (x / col[:, None]).view(n, m, k // group, group)
        row = torch.std(tile, dim=-1, correction=0, keepdim=True)
        tile /= torch.where(row > 0, row, 1.0)
        update = torch.std(tile.view_as(x), dim=1, correction=0)
        col *= torch.where(update > 0, update.clamp(0.25, 4), 1.0)
    return torch.maximum(col.clamp(2**-14, 2**14), x.abs().amax(1) / 1024).half()


class Packed(torch.nn.Module):
    """Storage for [expert, output channel, input channel] weights."""

    def __init__(self, shape, bits, group, device, *, compact=False):
        super().__init__()
        n, m, k = shape
        if (
            type(bits) is not int
            or type(group) is not int
            or bits not in (2, 3, 4)
            or group not in (32, 64, 128)
        ):
            raise ValueError("Use W2, W3 or W4 and groups of 32, 64 or 128")
        if not (
            1 <= n <= 256
            and m > 0
            and m % 16 == 0
            and k > 0
            and k % 128 == 0
            and n * m * k < 2**31
        ):
            raise ValueError(
                "Expected 1–256 experts, M a multiple of 16, K a multiple of 128 and <2^31 elements"
            )
        self.bits, self.group, self.shape = bits, group, (n, m, k)

        def allocate(name, shape, dtype=torch.float16):
            self.register_buffer(name, torch.empty(shape, device=device, dtype=dtype))

        allocate("low", (n, m, k // 8), torch.int32 if bits == 4 else torch.int16)
        allocate("high", (n, m, k // 16) if bits == 3 else (0,), torch.int16)
        if compact:
            allocate("scale", (n, m, k // group), torch.int16)
            allocate("bias", (n, m, 2))
        else:
            allocate("scale", (n, m, k // group))
            allocate("bias", (n, m, k // group))
        allocate("column", (n, k))

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def reference(self, start=0, end=None):
        """Independent eager PyTorch decoder, also usable on CPU."""
        if getattr(self, "trellis", False):
            from . import tc_matrix

            return tc_matrix.reference(self, start, end)
        n, m, k = self.shape
        start, end, _ = slice(start, end).indices(n)
        if end <= start:
            return torch.empty((0, m, k), device=self.low.device, dtype=torch.bfloat16)
        step = max(1, 2**24 // (m * k))
        if end - start > step:
            out = torch.empty(
                (end - start, m, k), device=self.low.device, dtype=torch.bfloat16
            )
            for i in range(start, end, step):
                out[i - start : i + step - start].copy_(
                    self.reference(i, min(i + step, end))
                )
            return out
        sl = slice(start, end)
        g = self.group
        if getattr(self, "fragment_words", False):
            from . import fragments

            q = fragments.reference(self, start, end)
        else:
            low = self.low[sl].to(torch.int32)
            lane = torch.arange(8, device=low.device, dtype=torch.int32)
            q = low[..., None] >> (lane * (4 if self.bits == 4 else 2))
            q &= 15 if self.bits == 4 else 3
            if self.bits == 3:
                q |= (
                    (self.high[sl].view(torch.uint8).to(torch.int32)[..., None] >> lane)
                    & 1
                ) << 2
            if getattr(self, "lane_words", False):
                q = q.view(-1, k // 128, 16, 16, 8).permute(0, 2, 1, 4, 3).contiguous()
        q = q.reshape(-1, m, k // g, g).float()
        if self.scale.dtype == torch.int16:
            grid = self.scale[sl].int()
            s = (grid & 255).float() * self.bias[sl, :, 0, None].float()
            b = (grid >> 8).float() * self.bias[sl, :, 1, None].float()
            q -= ((1 << self.bits) - 1) / 2
        else:
            s = self.scale[sl].float()
            b = self.bias[sl].float()
            if getattr(self, "lane_words", False):
                s = s.view(-1, k // 128, 4, 16).permute(0, 3, 1, 2).reshape_as(s)
                b = b.view(-1, k // 128, 4, 16).permute(0, 3, 1, 2).reshape_as(b)
        x = q * s[..., None] + b[..., None]
        return (x.flatten(-2) * self.column[sl, None, :].float()).bfloat16()


def _compact(out):
    # Quantize each group's step and midpoint to 8 bits each. Store a pair
    # of FP16 units per output row. A centered code makes roundoff in the
    # step independent of the positive integer origin of the stored codes.
    mid = ((1 << out.bits) - 1) / 2
    grid = torch.empty_like(out.scale, dtype=torch.int16)
    units = torch.empty((*out.shape[:2], 2), device=grid.device, dtype=torch.float16)
    for first in range(0, out.shape[0], 32):
        sl = slice(first, first + 32)
        scale = out.scale[sl].float()
        center = out.bias[sl].float() + scale * mid
        unit_s = (scale.amax(2, keepdim=True) / 255).clamp(min=2**-24).half()
        unit_b = (center.abs().amax(2, keepdim=True) / 127).clamp(min=2**-24).half()
        si = (scale / unit_s.float()).round().clamp_(0, 255).short()
        bi = (center / unit_b.float()).round().clamp_(-127, 127).short()
        grid[sl] = si | (bi << 8)
        units[sl] = torch.cat((unit_s, unit_b), dim=-1)
    out.scale = grid
    out.bias = units


@torch.no_grad()
def pack(
    weight,
    bits,
    *,
    group=64,
    iterations=3,
    steps=8,
    starts=4,
    compact=False,
    prior=None,
):
    """Fit a grid from the weights alone, in bounded scratch space."""
    if (
        weight.ndim != 3
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.is_neg()
    ):
        raise ValueError("Expected contiguous CUDA BF16 expert weights")
    if not (
        all(type(x) is int for x in (iterations, steps, starts))
        and type(compact) is bool
        and 0 <= iterations <= 8
        and 0 <= steps <= 16
        and 1 <= starts <= 4
    ):
        raise ValueError("Invalid normalization iterations, fit steps or initial grids")
    n, m, k = weight.shape
    if prior is not None and not (
        prior.shape == (n, k)
        and prior.dtype == torch.float32
        and prior.device == weight.device
        and prior.is_contiguous()
        and not prior.is_neg()
        and (prior > 0).all()
        and (prior <= 16).all()
    ):
        raise ValueError("Expected bounded input-channel weights per expert")
    out = Packed(weight.shape, bits, group, weight.device)
    if not (weight.abs().amax() <= 64):
        raise ValueError("Expected finite model weights with absolute value at most 64")
    chunk = max(1, 2**24 // (m * k))
    with torch.cuda.device(weight.device):
        for first in range(0, n, chunk):
            s = slice(first, first + chunk)
            w = weight[s]
            out.column[s] = _columns(w, group, iterations)
            r = 256 // group
            _fit[(w.numel() // (r * group),)](
                w,
                out.column[s],
                None if prior is None else prior[s],
                out.low[s],
                out.high[s].view(torch.uint8),
                out.scale[s],
                out.bias[s],
                m,
                k,
                bits,
                group,
                steps,
                starts,
                r,
                num_warps=4,
            )
        if not (
            torch.isfinite(out.column).all()
            & torch.isfinite(out.scale).all()
            & torch.isfinite(out.bias).all()
        ):
            raise ValueError("Non-finite metadata")
    if compact:
        _compact(out)
    return out
