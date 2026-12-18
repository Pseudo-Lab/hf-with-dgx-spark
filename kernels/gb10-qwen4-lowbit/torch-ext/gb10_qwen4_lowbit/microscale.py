"""Calibration-free 32-weight blocks with four parity-encoded scale bits.

The 16-byte payload for one block is interleaved with the other operands
of an m16n8k16 MMA. Each word holds eight magnitudes in bits 0:2 of
successive nibbles. Sign bits for even positions occupy the low half
and those for odd positions the high half. The parity of all signs and
magnitude LSBs in each lane gives one bit of the shared scale index.
This is an experimental weight format, not native E2M1 or MXFP4.
"""

from functools import cache

import torch
import triton
import triton.language as tl

from . import checks, front, parity, refine

MAGNITUDES = (4, 12, 20, 29, 40, 52, 68, 90)
SCALES = (12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 80, 112, 160)
FORMAT = 2052
# This optional table is part of a distinct Qwen4 cache format. These
# are positive BF16 bit patterns in row-major order, not float literals.
FIT_SHA256 = "f042d4331d87fee3715d7f426e650c7979defe14d8897c827866a10b2c5e8310"
FIT_LEVELS = (
    (14919, 15120, 15218, 15278, 15346, 15388, 15434, 15494),
    (14965, 15164, 15266, 15338, 15395, 15447, 15500, 15543),
    (15002, 15221, 15318, 15388, 15445, 15498, 15536, 15589),
    (15046, 15257, 15364, 15426, 15492, 15533, 15581, 15630),
    (15082, 15283, 15386, 15456, 15512, 15559, 15614, 15650),
    (15108, 15307, 15406, 15487, 15532, 15582, 15629, 15669),
    (15123, 15329, 15424, 15500, 15548, 15604, 15643, 15689),
    (15137, 15350, 15442, 15512, 15564, 15620, 15658, 15711),
    (15150, 15364, 15458, 15524, 15581, 15632, 15675, 15733),
    (15165, 15376, 15479, 15538, 15600, 15645, 15691, 15750),
    (15181, 15387, 15491, 15551, 15617, 15657, 15707, 15762),
    (15197, 15399, 15503, 15567, 15628, 15671, 15726, 15779),
    (15223, 15420, 15520, 15592, 15645, 15693, 15750, 15802),
    (15250, 15454, 15549, 15624, 15671, 15726, 15770, 15837),
    (15287, 15500, 15600, 15665, 15735, 15788, 15875, 15902),
    (15334, 15539, 15650, 15744, 15811, 15881, 15940, 16010),
)


@cache
def tables(device):
    # The canonical table rounds each product to BF16 just once. PRMT uses
    # separate eight-byte low and high planes. Neither depends on the model.
    levels = torch.tensor(
        [[a * b / 65536 for a in MAGNITUDES] for b in SCALES],
        dtype=torch.bfloat16,
        device=device,
    )
    book = (
        levels.view(torch.uint8)
        .reshape(16, 8, 2)
        .transpose(1, 2)
        .contiguous()
        .view(torch.int32)
    )
    return levels, book


def validate_shape(shape):
    if (
        type(shape) not in (tuple, torch.Size)
        or len(shape) != 3
        or not all(type(x) is int for x in shape)
        or not 1 <= shape[0] <= 256
        or tuple(shape[1:]) not in ((1024, 2048), (2048, 512))
    ):
        raise ValueError("Expected Qwen4 expert projection with 1..256 experts")
    n, m, k = shape
    return (n, m // 16, k // 64, 32, 4)


class Expert(torch.nn.Module):
    bits = 4
    group = 32
    fragment_words = False
    microscale = True

    def __init__(self, shape, device):
        super().__init__()
        size = validate_shape(shape)
        self.shape = tuple(shape)
        self.register_buffer("low", torch.empty(size, dtype=torch.int32, device=device))
        self.eval()

    def check(self):
        size = validate_shape(self.shape)
        if (
            self.training
            or self.bits != 4
            or self.group != 32
            or self.microscale is not True
            or type(self.fragment_words) is not bool
        ):
            raise ValueError("Unexpected four-bit expert metadata")
        refine._tensor(self.low, size, torch.int32, self.low.device, 16)
        return self.shape

    @property
    def nbytes(self):
        return self.low.nbytes

    def reference(self):
        """Restore with integer indexing and no Triton or Rust operations."""
        n, m, k = self.check()
        dev = self.low.device
        grid = tables(dev)[0]
        out = torch.empty((n, m, k), dtype=torch.bfloat16, device=dev)
        cols = torch.arange(4, device=dev)
        shifts = 4 * torch.arange(8, dtype=torch.int32, device=dev)
        for src, dst in zip(self.low.split(4), out.split(4), strict=True):
            words = (
                src.view(len(src), m // 16, k // 64, 8, 4, 2, 2)
                .permute(0, 1, 6, 3, 2, 5, 4)
                .reshape(-1, 4)
            )
            c = (words[:, :, None] >> shifts) & 15
            sign = (c.view(-1, 4, 2, 4).transpose(-2, -1).reshape(-1, 4, 8) >> 3).bool()
            bits = (c ^ (c >> 3)).sum(2) & 1
            sid = (bits << cols).sum(1)
            v = grid[sid[:, None, None], (c & 7).long()]
            v = torch.where(sign, -v, v)
            dst.copy_(v.view(-1, 4, 4, 2).transpose(1, 2).reshape_as(dst))
        return out


@triton.jit
def decode(
    Low,
    Grid,
    expert,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    tl.static_assert(T % 64 == 0)
    j = tl.arange(0, T // 8)
    at = ((expert * (M // 16) + row // 16) * (K // 64) + tile * (T // 64)) * 128
    col_at = (j // 8) * 128 + (j % 4) * 4 + (j % 8 // 4) * 2
    off = (at + row % 8 * 16 + row % 16 // 8)[:, None] + col_at[None, :]
    w = tl.load(Low + off, mask=valid, other=0).to(tl.uint32)
    p = (w ^ (w >> 3)) & 0x11111111
    p = p ^ (p >> 16)
    p = p ^ (p >> 8)
    p = (p ^ (p >> 4)) & 1
    sid = tl.sum(
        tl.reshape(p.to(tl.int32) << (j % 4)[None, :], (R, T // 32, 4)), axis=2
    )
    i = tl.arange(0, 8)
    mag = (w[:, :, None] >> (4 * i)[None, None, :]) & 7
    sign = (w[:, :, None] >> (3 + 4 * (i // 2) + 16 * (i % 2))[None, None, :]) & 1
    index = 8 * sid[:, :, None] + tl.reshape(mag.to(tl.int32), (R, T // 32, 32))
    bits = tl.load(Grid + index).to(tl.uint16, bitcast=True)
    bits = (bits.to(tl.uint32) | (tl.reshape(sign, (R, T // 32, 32)) << 15)).to(
        tl.uint16
    )
    bits = tl.permute(tl.reshape(bits, (R, T // 32, 4, 4, 2)), (0, 1, 3, 2, 4))
    v = tl.reshape(bits, (R, T)).to(tl.bfloat16, bitcast=True)
    return tl.where(valid, v, 0.0).to(tl.bfloat16)


@torch.no_grad()
def pack(x, *, lookup=True):
    """Choose a scale and constrained symbols per block, using the weights alone."""
    if type(lookup) is not bool:
        raise ValueError("Use a boolean for P4 table lookup")
    validate_shape(x.shape)
    if not checks.supported(x.device):
        raise ValueError("Use pinned GB10 for four-bit microscaling")
    refine._tensor(x, x.shape, torch.bfloat16, x.device, 4)
    lo, hi = torch.aminmax(x)
    if not bool((lo >= -8.0) & (hi <= 8.0)):
        raise ValueError("Expected finite Qwen4 BF16 expert weights in [-8,8]")
    w = Expert(x.shape, x.device)
    functions = parity._functions(x.device)
    levels = tables(x.device)[0].float()
    if lookup:
        # Build the dictionary in the same stream as the conversion. It
        # never becomes model state or a resident table during inference.
        book = torch.empty((0x4101, 16, 2), device=x.device, dtype=torch.int32)
        front._launch(
            functions["p4_dictionary"], (0x4101 * 16 + 127) // 128, 128, levels, book
        )
        front._launch(
            functions["p4_lookup"],
            x.numel() // 64,
            64,
            x,
            book,
            w.low,
            control=x.size(-1),
        )
    else:
        front._launch(
            functions["p4_encode"],
            x.numel() // 256,
            128,
            x,
            levels,
            w.low,
            control=x.size(-1),
        )
    return w


@torch.no_grad()
def audit_weights(w):
    """Apply native table selection and permutation to every packed word once."""
    n, m, k = w.check()
    dev = w.low.device
    out = torch.empty((n, m, k), device=dev, dtype=torch.bfloat16)
    front._launch(
        parity._functions(dev)["p4_restore"],
        n * m // 64,
        128,
        w.low,
        tables(dev)[1],
        out,
        rows=k // 64,
    )
    return out


def project(x, w, labels, mapped=None):
    n, m, k = w.check()
    dev = w.low.device
    if not w.fragment_words or not checks.supported(dev):
        raise ValueError("Use prepare_ and the pinned GB10 backend")
    slots = labels.numel()
    if not 8 <= slots <= 1024 or slots % 8:
        raise ValueError("Expected 1..128 top-eight routed positions")
    refine._tensor(labels, labels.shape, torch.int64, dev, 8)
    if mapped is not None:
        if front._tile_shape(mapped, slots):
            return front._packed_tiles(
                x, w, mapped, tables(dev)[1], x.new_empty((slots, m))
            )
        refine._tensor(mapped, (slots, 9), torch.int32, dev, 4)
    refine._tensor(x, (slots // 8 if k == 2048 else slots, k), torch.bfloat16, dev, 4)
    name = "p4_up" if k == 2048 else "p4_down"
    warps = 4 if k == 2048 else 8
    out = x.new_empty((slots, m))
    front._hit(name)
    front._launch(
        parity._functions(dev)[name],
        m // (16 * warps),
        32 * warps,
        x,
        w.low,
        tables(dev)[1],
        labels if mapped is None else mapped,
        out,
        rows=slots,
        control=n * 2 + int(mapped is not None),
    )
    return out


def inspect(layers, *, native):
    """Reject incompatible or shared matrices before moving any operands."""
    from . import w3
    from .model import PackedExperts

    if len(layers) != 40:
        raise ValueError("Expected 40 decoder blocks")
    seen = set()
    devices = set()
    for layer in layers:
        if (
            type(layer) is not PackedExperts
            or layer.training
            or layer._storage != layer._signature()
        ):
            raise ValueError("Expected original four-bit expert buffers")
        for w, shape in zip((layer.up, layer.down), checks.PROJECTIONS, strict=True):
            if type(w) is Expert:
                size = w.check()
            elif native:
                size = w3.validate(w, transformed=False)
            else:
                size = refine._check_base(w)
                if w.bits != 3:
                    raise ValueError("Only cyclic W3 can be mixed with P4")
            if (
                size != shape
                or id(w) in seen
                or getattr(w, "fragment_words", False)
                or (native and not checks.supported(w.low.device))
            ):
                raise ValueError(
                    "Expected 80 distinct unprepared P4 or cyclic W3 projections"
                )
            seen.add(id(w))
            devices.add(w.low.device)
    if len(devices) != 1:
        raise ValueError("Use one device")


def prepare(layers):
    """Validate the whole model before enabling the native MMA path."""
    from . import w3

    inspect(layers, native=True)
    device = layers[0].up.low.device
    qualify(device)
    if any(w.bits == 3 for layer in layers for w in (layer.up, layer.down)):
        checks.qualify(
            device,
            3,
            128,
            True,
            trellis=True,
            cyclic=True,
            fragments=True,
            rust_w3=True,
        )
    for layer in layers:
        for w in (layer.up, layer.down):
            if type(w) is Expert:
                w.fragment_words = True
            else:
                w3.transform(w)
        layer._storage = layer._signature()


@cache
def qualify(device):
    from . import kernels

    if not checks.supported(device):
        raise ValueError("Use a pinned GB10 device")
    gen = torch.Generator(device=device).manual_seed(37971)
    ids = torch.arange(8, device=device).view(1, -1)
    for shape in checks.PROJECTIONS:
        _, m, k = shape
        w = Expert((8, m, k), device)
        w.low.random_(-(1 << 31), 1 << 31, generator=gen)
        ref = w.reference()
        if not (
            torch.equal(ref.view(torch.int16), kernels.unpack(w).view(torch.int16))
            and torch.equal(ref.view(torch.int16), audit_weights(w).view(torch.int16))
        ):
            raise RuntimeError("Four-bit reconstruction changed BF16 operands")
        w.fragment_words = True
        x = torch.randn(
            (1 if k == 2048 else 8, k),
            device=device,
            generator=gen,
            dtype=torch.bfloat16,
        )
        expected = torch.bmm(ref, x.expand(8, k)[:, :, None]).squeeze(2)
        if not torch.equal(
            expected.view(torch.int16), project(x, w, ids).view(torch.int16)
        ):
            raise RuntimeError("Four-bit MMA did not reproduce BF16 BMM")
    return True
