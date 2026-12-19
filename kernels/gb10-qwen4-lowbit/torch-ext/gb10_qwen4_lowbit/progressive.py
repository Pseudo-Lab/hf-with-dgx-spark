"""Load a 2-, 3- or 4-bit prefix of a shared Qwen4 expert code.

The checkpoint-facing order is the little-endian block stream in
progressive.rs. Reorder once before graph capture. Device projection uses
private tables and never unpacks a BF16 matrix or calls the reference.
"""

from dataclasses import dataclass

import torch

from . import checks, front, microscale, parity, refine


def _validate(payload, levels, bits):
    if type(bits) is not int or bits not in (2, 3, 4):
        raise ValueError("Select the 2, 3 or 4-bit prefix")
    if not isinstance(payload, torch.Tensor) or payload.ndim != 4:
        raise ValueError("Expected expert, row, 32-column group, byte")
    n, m, g, b = payload.shape
    shape = (n, m, g * 32)
    microscale.validate_shape(shape)
    if b != bits * 4:
        raise ValueError("Pass exactly the retained bytes of every block")
    refine._tensor(payload, (n, m, g, b), torch.uint8, payload.device, 1)
    refine._tensor(levels, (16, 1 << (bits - 1)), torch.bfloat16, payload.device, 2)
    if payload.device.type not in ("cpu", "cuda") or not bool(
        ((levels > 0) & (levels <= 8)).all()
    ):
        raise ValueError("Expected finite positive BF16 magnitudes up to eight")
    return shape


def _symbols(payload, bits):
    # This conversion runs once per load, with a bounded number of experts.
    shifts = 2 * torch.arange(4, device=payload.device, dtype=torch.uint8)
    pair = ((payload[..., :8, None] >> shifts) & 3).flatten(-2)
    symbols = (pair & 1) | ((pair & 2) << 2)
    for j in range(bits - 2):
        v = payload[..., 8 + j * 4 : 12 + j * 4, None]
        plane = (
            (v >> torch.arange(8, device=v.device, dtype=torch.uint8)) & 1
        ).flatten(-2)
        symbols |= plane << (1 + j)
    return symbols


@torch.no_grad()
def reference(payload, levels, bits):
    """Unpack by slicing bytes, without the MMA layout or a CUDA Rust call."""
    n, m, k = _validate(payload, levels, bits)
    device = payload.device
    out = torch.empty((n, m, k), device=device, dtype=torch.bfloat16)
    for raw, dst in zip(payload.split(2), out.split(2), strict=True):
        u = raw.reshape(-1, bits * 4)
        i = torch.arange(32, device=device)
        pair = (u[:, i // 4].int() >> (2 * (i % 4))) & 3
        mag = pair & 1
        for h in range(bits - 2):
            byte = u[:, 8 + 4 * h + i // 8].int()
            mag = mag | (((byte >> (i % 8)) & 1) << (h + 1))
        votes = ((pair >> 1) ^ (pair & 1)).reshape(-1, 4, 4, 2).sum((1, 3)) & 1
        scale = (votes << torch.arange(4, device=device)).sum(1)
        val = levels[scale[:, None], mag]
        dst.copy_(torch.where(pair >= 2, -val, val).reshape_as(dst))
    return out


def _table(levels, bits):
    if bits == 2:
        return levels.view(torch.int32).flatten().clone()
    if bits == 3:
        a, b, c, d = levels.unbind(1)
        levels = torch.stack((a, b, -a, -b, c, d, -c, -d), 1)
    return (
        levels.view(torch.uint8)
        .view(16, 8, 2)
        .transpose(1, 2)
        .contiguous()
        .view(torch.int32)
        .flatten()
    )


def _tile(part, bits):
    n, m, g, _ = part.shape
    z = _symbols(part, bits).reshape(n, m // 16, 2, 8, g // 2, 2, 4, 4, 2)
    z = z.permute(0, 1, 4, 3, 7, 5, 2, 6, 8).reshape(-1, 4, 8).int()
    shift = torch.arange(8, device=part.device, dtype=torch.int32) * 4
    if bits == 4:
        # Original P4 stores the signs of the even columns together.
        signs = (z & 8).view(-1, 4, 4, 2).transpose(-1, -2).reshape_as(z)
        return ((((z & 7) | signs) << shift).sum(-1, dtype=torch.int32).flatten(), None)
    # Natural pairs 01,23 become the even and odd nibbles of a
    # selector. A single PRMT produces both values at two bits.
    z = z.view(-1, 4, 2, 2, 2).transpose(-1, -2).reshape(-1, 4, 8)
    pair = (z & 1) | ((z & 8) >> 2)
    low = ((pair[:, ::2] | (pair[:, 1::2] << 2)) << shift).sum(-1, dtype=torch.int32)
    high = None
    if bits == 3:
        extra = torch.arange(4, device=z.device, dtype=torch.int32)[:, None]
        high = (((z >> 1) & 1) << (shift + extra)).sum((1, 2), dtype=torch.int32)
    return low.flatten(), high


@dataclass(frozen=True, eq=False)
class Projection:
    shape: tuple
    bits: int
    low: torch.Tensor
    table: torch.Tensor

    def validate(self):
        microscale.validate_shape(self.shape)
        n, m, k = self.shape
        if (
            type(self.bits) is not int
            or self.bits not in (2, 3, 4)
            or not isinstance(self.low, torch.Tensor)
        ):
            raise ValueError("Invalid prefix width or buffer")
        dev = self.low.device
        refine._tensor(self.low, (n * m * k * self.bits // 32,), torch.int32, dev, 16)
        refine._tensor(self.table, (16 if self.bits == 2 else 64,), torch.int32, dev, 8)
        return n, m, k

    def project(self, x, labels):
        """One BF16 row for each of eight routes. Invalid experts produce zeros."""
        n, m, k = self.validate()
        dev = self.low.device
        if (
            not checks.supported(dev)
            or not isinstance(labels, torch.Tensor)
            or labels.ndim != 2
        ):
            raise ValueError("Expected a GB10 top-eight expert projection")
        rows = labels.size(0)
        if not 1 <= rows <= 128:
            raise ValueError("Use 1..128 routed positions")
        refine._tensor(labels, (rows, 8), torch.long, dev, 8)
        refine._tensor(x, (rows if k == 2048 else rows * 8, k), torch.bfloat16, dev, 4)
        prefix = "p4" if self.bits == 4 else f"prefix{self.bits}"
        op = prefix + ("_up" if k == 2048 else "_down")
        warps = 4 if k == 2048 else 8
        out = x.new_empty((rows * 8, m))
        front._hit(op)
        front._launch(
            parity._functions(dev)[op],
            m // (16 * warps),
            warps * 32,
            x,
            self.low,
            self.table,
            labels,
            out,
            rows=rows * 8,
            control=n * 2,
        )
        return out


@torch.no_grad()
def prepare(payload, levels, bits):
    """Build the selected prefix from already truncated 32-weight blocks."""
    shape = _validate(payload, levels, bits)
    n, m, k = shape
    size = m * k // 32
    data = payload.new_empty((n * size * bits,), dtype=torch.int32)
    stride = size * (4 if bits == 4 else 2)
    for pos in range(0, n, 2):
        part = payload[pos : pos + 2]
        low, extra = _tile(part, bits)
        data.narrow(0, pos * stride, low.numel()).copy_(low)
        if bits == 3:
            data.narrow(0, (2 * n + pos) * size, extra.numel()).copy_(extra)
    result = Projection(shape, bits, data, _table(levels, bits))
    result.validate()
    return result


@torch.no_grad()
def dictionary(levels):
    """Build once from the three BF16 books of the joint fit."""
    if (
        type(levels) is not tuple
        or len(levels) != 3
        or not isinstance(levels[0], torch.Tensor)
    ):
        raise ValueError("Supply three positive prefix tables")
    dev = levels[0].device
    if not checks.supported(dev) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Build a dictionary on GB10 before graph capture")
    for k, t in enumerate(levels):
        refine._tensor(t, (16, 2 << k), torch.bfloat16, dev, 2)
    raw = torch.cat([t.flatten() for t in levels]).float()
    if not bool(((raw > 0) & (raw <= 8)).all()):
        raise ValueError("Invalid progressive levels")
    lut = raw.new_empty((16641, 16, 3), dtype=torch.int32)
    front._hit("prefix_dictionary")
    front._launch(
        parity._functions(dev)["prefix_dictionary"],
        (16641 * 16 + 127) // 128,
        128,
        raw,
        lut,
    )
    return lut


@torch.no_grad()
def encode(x, lut):
    """Create the reusable 16-byte representation. No activation input."""
    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        raise ValueError("Expected a BF16 expert matrix")
    dev = x.device
    if not checks.supported(dev) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Encode while preparing a model on GB10")
    n, m, k = x.shape
    if not (1 <= n <= 256 and 1 <= m <= 2048 and k in (512, 2048)):
        raise ValueError("Expected a full Qwen4 expert row")
    refine._tensor(x, (n, m, k), torch.bfloat16, dev, 2)
    refine._tensor(lut, (16641, 16, 3), torch.int32, dev, 4)
    if not bool((x.abs() <= 8).all()):
        raise ValueError("Invalid BF16 weights")
    out = x.new_empty((n, m, k // 32, 16), dtype=torch.uint8)
    front._hit("prefix_encode")
    front._launch(
        parity._functions(dev)["prefix_encode"], x.numel() // 64, 64, x, lut, out
    )
    return out


@torch.no_grad()
def load_prefix(payload, levels, bits):
    """Convert a stored 2/3/4-bit stream in one CUDA launch, ignoring later planes."""
    if (
        not isinstance(payload, torch.Tensor)
        or payload.ndim != 4
        or type(bits) is not int
        or bits not in (2, 3, 4)
    ):
        raise ValueError("Expected a Qwen4 expert stream and a 2, 3 or 4-bit prefix")
    n, m, g, width = payload.shape
    shape = (n, m, g * 32)
    microscale.validate_shape(shape)
    dev = payload.device
    if (
        width not in (8, 12, 16)
        or width < 4 * bits
        or not checks.supported(dev)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Load a complete prefix on GB10 before graph capture")
    refine._tensor(payload, (n, m, g, width), torch.uint8, dev, 4)
    refine._tensor(levels, (16, 1 << (bits - 1)), torch.bfloat16, dev, 2)
    if not bool(((levels > 0) & (levels <= 8)).all()):
        raise ValueError("Invalid BF16 magnitudes")
    name = f"prefix_tile{bits}"
    out = payload.new_empty((n * m * g * bits,), dtype=torch.int32)
    front._hit(name)
    front._launch(
        parity._functions(dev)[name],
        n * m * g // 128,
        128,
        payload,
        out,
        control=(width // 4) * 2 + int(g == 64),
    )
    result = Projection(shape, bits, out, _table(levels, bits))
    result.validate()
    return result


@torch.no_grad()
def share_two(projection, levels):
    """View a loaded three-bit projection's coarse plane and keep its storage alive."""
    if type(projection) is not Projection or projection.bits != 3:
        raise ValueError("The two-bit view requires a prepared three-bit source")
    n, m, k = projection.validate()
    dev = projection.low.device
    if not checks.supported(dev) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Create a two-bit view on GB10 before graph capture")
    refine._tensor(levels, (16, 2), torch.bfloat16, dev, 2)
    if not bool(((levels > 0) & (levels <= 8)).all()):
        raise ValueError("Invalid BF16 levels")
    view = Projection(
        (n, m, k), 2, projection.low[: n * m * k // 16], _table(levels, 2)
    )
    view.validate()
    return view
