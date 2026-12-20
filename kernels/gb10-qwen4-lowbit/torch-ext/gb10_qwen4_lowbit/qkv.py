"""Lossless attention projections for the single-position Qwen4 decoder.

The reference is an aligned one-row BF16 input and weight matrix.
Even for a sliced input use that canonical ordering: PyTorch may pick
a different reduction for the same data at a different address.
Preserve the single-position GEMV's sixteen accumulation lanes. A warp
reads two or four 1024-column segments with the existing exponent decoder. The
permutation below is applied once, before packing, never per token.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from types import MappingProxyType

import torch

from . import exponent

M, K = 8192, 2048
WARPS = {1: 4, 2: 4, 4: 4, 6: 2, 8: 4, 10: 4, 12: 4, 14: 4, 16: 4}
VECTOR = (
    10,
    12,
    14,
    16,
)

INPUT_WARPS = {1: 8, 2: 1, 4: 4, 6: 8, 8: 8, 10: 2, 12: 1, 14: 1, 16: 8}
OUTPUT_WARPS = {1: 2, 2: 4, 4: 1, 6: 8, 8: 1, 10: 4, 12: 4, 14: 8, 16: 8}
SHARED_WARPS = 8
# Keep single-position and wide batch choices distinct from MTP verification.
VECTOR_INPUT = {**INPUT_WARPS, 2: 1, 4: 1, 6: 1, 8: 1}
VECTOR_OUTPUT = {**OUTPUT_WARPS, 2: 4, 4: 4, 6: 4, 8: 4}
_NARROW = ContextVar("gb10_qkv_narrow", default=None)
_TARGETS = MappingProxyType(
    {
        "joint_6": ("narrow_bf_24", 4),
        "joint_8": ("narrow_bf_54", 8),
        "query_6": ("narrow_bf_24", 4),
        "query_8": ("narrow_bf_54", 8),
        "out_2": ("narrow_bf_68", 2),
        "out_4": ("narrow_bf_74", 4),
        "out_6": ("narrow_bf_84", 8),
        "out_8": ("narrow_bf_98", 8),
    }
)


@contextmanager
def narrow(device, enabled=True):
    """Choose the narrow kernels while building matching short BF16 graphs."""
    if type(enabled) is not bool:
        raise ValueError("Expected a boolean dispatch")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Select narrow projection kernels before capture")
    token = _NARROW.set(enabled)
    try:
        if enabled:
            qualify(device, projections=True)
        yield
    finally:
        _NARROW.reset(token)


NAMES = (
    tuple(sorted({v[0] for v in _TARGETS.values()}))
    + (
        "attn_out_shared",
        "vattn_out_shared",
        "attn_in_d32",
        "bf16_in128",
        "bf16_out128",
        "bf16_compact_in128",
        "bf16_compact_out128",
        "bf16_prepared_in128",
        "bf16_prepared_out128",
    )
    + tuple(
        f"{prefix}_d{d}"
        for prefix in ("qkv", "attn_in", "attn_out", "vattn_in", "vattn_out")
        for d in WARPS
    )
)
# Each projection is still a separate linear operator for unmodified
# prompt inference. The separate panel API handles 17..32 input rows.
EXTRA = {
    "in_proj_z": (2, 2048, 2048),
    "out_proj": (1, 2048, 4096),
    "q_proj": (4, 2048, 2048),
    "o_proj": (1, 2048, 4096),
}

# A pair of rows owns K/1024 tiles. The remaining axes are independent
# of K. The last transpose matches the warp layout in exponent::Data.
_ORDER = (0, 2, 5, 1, 7, 3, 4, 8, 6)
_INVERSE = tuple(_ORDER.index(i) for i in range(len(_ORDER)))


def _axes(k):
    return 2, k // 1024, 8, 2, 2, 2, 4, 4


def _shuffle(raw):
    permuted = raw.view(-1, *_axes(raw.size(-1))).permute(_ORDER).contiguous()
    return permuted.view(-1, 16, 16, 128).transpose(1, 2).contiguous()


def _undo(raw, k=K):
    axes = _axes(k)
    shape = tuple(axes[i - 1] for i in _ORDER[1:])
    flat = raw.view(-1, 16, 16, 128).transpose(1, 2).contiguous()
    return flat.view(-1, *shape).permute(_INVERSE).contiguous().view(-1, k)


class _Matrix(torch.nn.Module):
    bits = 11
    group = 64

    def __init__(self, raw, binding, *, vectorized=False):
        super().__init__()
        if not (
            raw.shape == self.shape
            and raw.dtype == torch.bfloat16
            and raw.is_cuda
            and raw.is_contiguous()
            and not raw.is_neg()
            and raw.device.index == torch.cuda.current_device()
        ):
            raise ValueError("Expected a contiguous BF16 attention matrix on GB10")
        self.tiles = exponent.Tiles(
            _shuffle(raw).view(-1, 1024, K), binding, vectorized=vectorized
        )
        self.eval()
        if not torch.equal(self.restore().view(torch.int16), raw.view(torch.int16)):
            raise RuntimeError("Attention conversion changed raw BF16 bits")

    @property
    def low(self):
        return self.tiles.low

    @property
    def nbytes(self):
        return self.tiles.nbytes

    def restore(self):
        return _undo(self.tiles.restore(), self.shape[-1]).view(self.shape)

    def _check_input(self, x, *, limit=16):
        k = self.shape[-1]
        if not (
            x.is_contiguous()
            and not x.is_neg()
            and x.device == self.low.device
            and x.device.index == torch.cuda.current_device()
            and x.dtype == torch.bfloat16
            and x.ndim >= 1
            and x.size(-1) == k
            and k <= x.numel() <= limit * k
        ):
            raise ValueError(f"Expected 1 to {limit} BF16 rows on the weight device")
        return x.view(-1, k)

    def linear(self, x):
        out = self._project(self._check_input(x))
        return out.view(*x.shape[:-1], self.shape[0] * self.shape[1])


class QKV(_Matrix):
    shape = (4, 2048, K)

    def _project(self, x):
        from .pairs import _pack_words

        if self.tiles.vectorized:
            return _apply(x, self)[0]
        n = x.size(0)
        width = next(d for d in WARPS if n <= d)
        threads = 32 * WARPS[width]
        packed = (
            x if n == 1 else _pack_words(x, n, K, width, 8 if width in VECTOR else 2)
        )
        out = x.new_empty((width, M))
        tile = self.tiles
        _, functions, launch = tile.binding
        launch(
            functions[f"qkv_d{width}"],
            M * 16 // threads,
            threads,
            packed,
            tile.low,
            tile.high,
            tile.literals,
            out,
        )
        return out[:n]


class Projection(_Matrix):
    """Sparse queries, linear gates, and both attention output matrices."""

    def __init__(self, raw, binding, *, share_input=True, vectorized=False):
        if type(share_input) is not bool:
            raise ValueError("Expected a boolean input sharing mode")
        self.share_input = share_input
        if tuple(raw.shape) not in EXTRA.values():
            raise ValueError("Unexpected projection shape")
        self.shape = tuple(raw.shape)
        super().__init__(raw, binding, vectorized=vectorized)

    def _project(self, x):
        return _apply(x, self)[0]


def _apply(x, first, second=None):
    from .pairs import _pack_words

    n, k = x.shape
    width = 32 if n > 16 else next(d for d in WARPS if n <= d)
    inputs = k == K
    vec = first.tiles.vectorized
    if width == 32:
        if (
            not inputs
            or vec
            or n > width
            or first.shape != QKV.shape
            or (
                second is not None
                and (second.shape != EXTRA["in_proj_z"] or second.tiles.vectorized)
            )
        ):
            raise ValueError("Invalid attention panel geometry")
        warps = 8
    elif vec:
        warps = (VECTOR_INPUT if inputs else VECTOR_OUTPUT)[width]
    else:
        warps = (INPUT_WARPS if inputs else OUTPUT_WARPS)[width]
    size = 8 if width >= 6 else 2
    packed = x if n == 1 else _pack_words(x, n, k, width, size)
    m = first.shape[0] * first.shape[1]
    rows = (m, 4096) if second is not None else (m,)
    y = x.new_empty((sum(rows) * width,))
    data = first.tiles
    args = (data.low, data.high, data.literals)
    if inputs:
        gate = data if second is None else second.tiles
        args += (gate.low, gate.high, gate.literals)
    prefix = "attn_in" if inputs else "attn_out"
    name = f"{prefix}_d{width}"
    if not inputs and width == 1 and first.share_input:
        name = "attn_out_shared"
        warps = SHARED_WARPS
    if vec:
        name = "v" + name
    use = _NARROW.get()
    if use is not None and width in (2, 4, 6, 8) and not vec:
        from . import front

        proj = ("joint" if second is not None else "query") if inputs else "out"
        # A standalone Z gate has only 4096 output channels. It does
        # not use the 8192-channel narrow query or joint entry.
        eligible = (
            inputs
            and m == 8192
            or not inputs
            and m == 2048
            and k == 4096
            and second is None
        )
        choice = _TARGETS.get(f"{proj}_{width}")
        if use and choice and eligible:
            name, warps = choice
            if not inputs:
                # The main and Z triples share a fixed eight-pointer ABI.
                # The K=4096 specialization never reads its Z arguments.
                args += args
        if eligible:
            front._hit(proj + ":" + name)
    _, functions, launch = data.binding
    launch(
        functions[name],
        sum(rows) // (2 * warps),
        32 * warps,
        packed,
        *args,
        y,
    )
    parts = y.split([d * width for d in rows])
    return tuple(t.view(width, d)[:n] for t, d in zip(parts, rows, strict=True))


def panel(x, first, second=None):
    """Share one read across two sets of attention inputs, never their state."""
    from . import front
    from .checks import _CAPTURING

    if second is None:
        valid = type(first) is Projection and first.shape == EXTRA["q_proj"]
    else:
        valid = (
            type(first) is QKV
            and type(second) is Projection
            and second.shape == EXTRA["in_proj_z"]
            and second.low.device == first.low.device
            and not second.tiles.vectorized
        )
    if not valid or first.tiles.vectorized:
        raise ValueError("Use the ordinary Rust query or joint QKV and Z layout")
    rows = first._check_input(x, limit=32)
    if rows.size(0) < 17:
        raise ValueError("Use 17..32 BF16 rows in an attention panel")
    if _CAPTURING.get():
        front._hit("panel_query" if second is None else "panel_joint")
    return tuple(y.view(*x.shape[:-1], y.size(1)) for y in _apply(rows, first, second))


def panel_parts(op, parts, indexed):
    """One or two outputs per part, split at the original row boundaries."""
    x = torch.cat(parts)
    sizes = [t.size(0) for t in parts]
    if indexed:
        outputs = panel(x, op.q_proj.packed)
    else:
        outputs = panel(x, op.in_proj_qkv.packed, op.in_proj_z.packed)
    return tuple(zip(*(t.split(sizes) for t in outputs), strict=True))


def panel_ready(runner):
    for i, layer in enumerate(runner.text.layers):
        if i in runner.prefixes:
            wanted = [(layer.self_attn.q_proj.packed, Projection)]
        else:
            wanted = [
                (layer.linear_attn.in_proj_qkv.packed, QKV),
                (layer.linear_attn.in_proj_z.packed, Projection),
            ]
        if any(type(w) is not kind or w.tiles.vectorized for w, kind in wanted):
            raise ValueError("Use --attn-tile 32 with ordinary --rust-attn-proj")


def joint(x, qkv, gate):
    if not (
        type(qkv) is QKV
        and type(gate) is Projection
        and gate.shape == EXTRA["in_proj_z"]
        and gate.low.device == qkv.low.device
        and gate.tiles.vectorized == qkv.tiles.vectorized
    ):
        raise ValueError("Expected the linear-attention QKV and Z matrices")
    a, b = _apply(qkv._check_input(x), qkv, gate)
    return a.view(*x.shape[:-1], M), b.view(*x.shape[:-1], 4096)


def _edge_row(w):
    # One output channel is enough to distinguish split mul/add from RN FMA.
    row = w[0, 3]
    row.zero_()
    row[:128:32] = row.new_tensor([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)])


def _check_edge(packed, x):
    # Independent integer oracle. Products in 2**-150 units are
    # 2, 1, 65536, -2. With one rounding per term the FP32 sum
    # is 32769 * 2**-149. Splitting the operations gives 32768
    # and converts a halfway tie to BF16 zero.
    edge = x.new_zeros((1, x.size(-1)))
    edge[:, :128:32] = 2.0**-133
    word = packed.linear(edge)[0, 3].view(torch.int16)
    if word.item() != 1:
        raise RuntimeError("Single-position projection lost a BF16 subnormal")


@cache
@torch.inference_mode()
def _check(context, device, projections=False, vectorized=False, narrow_mode=False):
    from . import front

    if narrow_mode != (_NARROW.get() is True):
        raise RuntimeError("Changed qualification policy")

    binding = (*front._functions(context, device.index), front._launch)
    rng = torch.Generator(device=device).manual_seed(4567)
    raw = (
        torch.randn(QKV.shape, device=device, dtype=torch.bfloat16, generator=rng)
        * 0.03125
    )
    raw[:, 0].zero_()
    raw[0, 2, 17::128] *= 2**18
    _edge_row(raw)
    obj = QKV(raw, binding, vectorized=vectorized)
    x = torch.randn(16, K, device=device, dtype=raw.dtype, generator=rng)
    _check_edge(obj, x)
    expected = torch.cat(
        [torch.nn.functional.linear(v, raw.view(M, K)) for v in x.split(1)]
    )
    for length in range(1, 17):
        result = obj.linear(x[:length])
        if not torch.equal(
            expected[:length].view(torch.int16), result.view(torch.int16)
        ):
            raise RuntimeError("CUDA Rust QKV changed BF16 GEMV")
    if projections:
        _qualify_extra(device, rng, binding, obj, expected, x)
    return binding


def _qualify_extra(device, rng, binding, qkv, expected, x):
    for kind in ("in_proj_z", "q_proj", "out_proj"):
        shape = EXTRA[kind]
        raw = torch.randn(shape, device=device, dtype=x.dtype, generator=rng) / 32
        raw[:, 0].zero_()
        raw[0, 1, 5::128] *= 2**18
        _edge_row(raw)
        packed = Projection(raw, binding, vectorized=qkv.tiles.vectorized)
        k = shape[-1]
        z = (
            x
            if k == K
            else torch.randn(16, k, device=device, dtype=x.dtype, generator=rng)
        )
        _check_edge(packed, z)
        target = torch.cat(
            [torch.nn.functional.linear(t, raw.view(-1, k)) for t in z.split(1)]
        )
        if k == 4096:
            # Qualify both paths before any capture. The shared path only
            # needs BF16 alignment and also handles odd storage offsets.
            unaligned = torch.empty(k + 1, device=device, dtype=z.dtype)[1:].view(1, k)
            unaligned.copy_(z[:1])
            for mode in (False, True):
                packed.share_input = mode
                if not mode:
                    _check_edge(packed, z)
                test = packed.linear(unaligned)
                if not torch.equal(
                    test.view(torch.int16), target[:1].view(torch.int16)
                ):
                    raise RuntimeError(
                        "Rust output projection changed single-position bits"
                    )
        if k == K and not qkv.tiles.vectorized:
            # Every padding length has independent, non-identical rows.
            xx = torch.cat((x, -x.roll(3, 0)))
            joint_input = kind == "in_proj_z"
            a, b = (qkv, packed) if joint_input else (packed, None)
            targets = [expected, target] if joint_input else [target]
            extra = _apply(xx[16:], a, b)
            refs = [torch.cat((u, v)) for u, v in zip(targets, extra, strict=True)]
            for n in range(17, 33):
                results = panel(xx[:n], a, b)
                for result, ref in zip(results, refs, strict=True):
                    if not torch.equal(
                        result.view(torch.int16), ref[:n].view(torch.int16)
                    ):
                        raise RuntimeError(
                            f"Attention panel changed {kind} at width {n}"
                        )
        for n in range(1, 17):
            cases = [(packed.linear(z[:n]), target[:n])]
            if kind == "in_proj_z":
                a, b = joint(x[:n], qkv, packed)
                cases.extend([(a, expected[:n]), (b, target[:n])])
            for actual, original in cases:
                if not torch.equal(
                    actual.view(torch.int16), original.view(torch.int16)
                ):
                    raise RuntimeError(f"Rust {kind} changed BF16 GEMV at width {n}")


def qualify(device, *, projections=False, vectorized=False):
    from cuda.bindings import driver as cu

    from . import front

    if front.qualify(device) is None:
        raise RuntimeError("Rust QKV requires the qualified GB10 runtime")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    if type(vectorized) is not bool:
        raise ValueError("Expected a boolean attention layout")
    return _check(int(ctx), device, projections, vectorized, _NARROW.get() is True)


def select(model, *, projections=False, vectorized=False):
    from . import dense

    ops = [
        getattr(owner, attr)
        for owner, attr in dense.targets(model, "extended")
        if attr == "in_proj_qkv"
    ]
    if len(ops) != 30 or not all(
        type(op) is dense.PackedLinear
        and op.packed.bits == 12
        and op.packed.shape == QKV.shape
        and op._signature() == op._storage
        and op.packed.low.device == ops[0].packed.low.device
        for op in ops
    ):
        raise ValueError("Use 30 lossless Qwen4 QKV projections before conversion")
    dev = ops[0].packed.low.device
    return ops, qualify(dev, projections=projections, vectorized=vectorized)


def select_extra(model, device):
    from collections import Counter

    from . import dense

    selected = []
    counts = Counter()
    for owner, attr in dense.targets(model, "extended"):
        if attr not in EXTRA:
            continue
        op = getattr(owner, attr)
        if not (
            type(op) is dense.PackedLinear
            and op.packed.bits == 12
            and op.packed.shape == EXTRA[attr]
            and op._signature() == op._storage
            and op.packed.low.device == device
        ):
            raise ValueError(f"Expected a lossless {attr} projection")
        counts[attr] += 1
        selected.append(op)
    if counts != {"in_proj_z": 30, "out_proj": 30, "q_proj": 10, "o_proj": 10}:
        raise ValueError("Expected all Qwen4 attention projections")
    return selected


def convert(ops, binding, layout=QKV, *, vectorized=False):
    from .kernels import unpack

    for op in ops:
        op.packed = layout(unpack(op.packed), binding, vectorized=vectorized)
        op._storage = op._signature()
