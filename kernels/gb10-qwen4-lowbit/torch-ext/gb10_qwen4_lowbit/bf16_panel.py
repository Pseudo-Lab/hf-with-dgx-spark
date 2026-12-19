"""Lossless 128-row projections. All stateful operations still advance by 16."""

import torch

from . import exponent, front, pairs, qkv
from .dense import PackedLinear

# Output channels per warp, 16-row panels per warp, warps per CTA.
_LAYOUTS = {"joint": (4, 2, 4), "query": (4, 2, 4), "out": (4, 2, 2)}


def _weights(op, name, device):
    shape = qkv.QKV.shape if name == "in_proj_qkv" else qkv.EXTRA[name]
    kind = qkv.QKV if name == "in_proj_qkv" else qkv.Projection
    if (
        type(op) is not PackedLinear
        or op.training
        or type(op.packed) is not kind
        or op.packed.shape != shape
        or type(op.packed.tiles) is not exponent.Tiles
        or op._storage != op._signature()
    ):
        raise ValueError("Expected the original lossless attention projection")
    t = op.packed.tiles
    n = shape[0] * shape[1] * shape[2] // 64
    return _tiles(t, n, device)


def _tiles(t, n, device):
    if not (
        t.low.shape == (n, 16)
        and t.high.shape == (n, 7)
        and t.literals.ndim == 2
        and t.literals.shape[1] == 16
        and t.literals.size(0) <= n
        and all(
            w.device == device
            and w.is_cuda
            and w.dtype == torch.int32
            and w.is_contiguous()
            and not w.is_neg()
            and w.data_ptr() % 16 == 0
            for w in (t.low, t.high, t.literals)
        )
    ):
        raise ValueError("Expected aligned, non-vectorized BF16 exponent tiles")
    return t


def _tags(t):
    # Signed int32 negative values with upper byte 0xff are escapes.
    tags = t.high.view(-1, 224)[:, 192:]
    return (
        (tags >= 0) | (tags < -(1 << 24)) | ((tags & 0xFFFFFF) < t.literals.size(0))
    ).all()


def _project(binding, x, first, second=None):
    if not (
        binding is not None
        and x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not x.is_neg()
        and x.ndim == 3
        and tuple(x.shape[:2]) == (128, 1)
        and x.shape[-1] in (2048, 4096)
    ):
        raise ValueError("Expected 128 contiguous BF16 positions on the active GB10")
    k = x.size(-1)
    if second is not None:
        if k != 2048:
            raise ValueError("Only QKV and Z can share a launch")
        name, mode, widths = "in_proj_qkv", "joint", (8192, 4096)
    elif k == 2048:
        name, mode, widths = "q_proj", "query", (8192,)
    else:
        name, mode, widths = "out_proj", "out", (2048,)
    a = _weights(first, name, x.device)
    b = a if second is None else _weights(second, "in_proj_z", x.device)
    packed = pairs._pack_words(x, 128, k, 128, 16)
    if not packed.is_contiguous() or packed.data_ptr() % 32:
        raise ValueError("Expected a 32-byte aligned attention input")
    channels, panels, warps = _LAYOUTS[mode]
    out = x.new_empty(sum(widths) * 128)
    key = f"bf16_{mode}128"
    _, functions, launch = binding
    front._hit(key)
    launch(
        functions["bf16_in128" if k == 2048 else "bf16_out128"],
        sum(widths) // (channels * warps) * (8 // panels),
        32 * warps,
        packed,
        a.low,
        a.high,
        a.literals,
        b.low,
        b.high,
        b.literals,
        out,
    )
    return tuple(y.view(128, 1, -1) for y in out.split([128 * w for w in widths]))


def _join(parts):
    if len(parts) != 8 or any(
        t.size(0) != 16 or t.dtype != torch.bfloat16 for t in parts
    ):
        raise ValueError("Expected eight ordered 16-row BF16 stripes")
    return torch.cat(parts)


def inputs(binding, op, parts, indexed):
    x = _join(parts)
    result = (
        _project(binding, x, op.q_proj)
        if indexed
        else _project(binding, x, op.in_proj_qkv, op.in_proj_z)
    )
    return tuple(zip(*(y.split(16) for y in result), strict=True))


def outputs(binding, op, parts):
    (y,) = _project(binding, _join(parts), op)
    return y.split(16)


def check_wave(runner):
    """Validate all indirect reads and compare three real matrices before capture."""
    flags = []
    for i, layer in enumerate(runner.text.layers):
        if i in runner.prefixes:
            op = layer.self_attn
            names = ("q_proj", "o_proj")
        else:
            op = layer.linear_attn
            names = ("in_proj_qkv", "in_proj_z", "out_proj")
        for name in names:
            flags.append(_tags(_weights(getattr(op, name), name, runner.device)))
    if len(flags) != 110 or not torch.stack(flags).all():
        raise ValueError("Expected 110 lossless matrices with in-range literal indices")
    a = runner.text.layers[0].linear_attn
    b = runner.text.layers[3].self_attn
    checks = []
    for k, ops in (
        (2048, (a.in_proj_qkv, a.in_proj_z)),
        (2048, (b.q_proj,)),
        (4096, (b.o_proj,)),
    ):
        vals = torch.arange(128 * k, device=runner.device)
        x = (((vals * 31) % 523 - 261) / 128).bfloat16().view(128, 1, k)
        x[30::32].fill_(-0.0)
        x[31::32] *= 2.0**-131
        test = _project(runner.front, x, *ops)
        width = 32 if k == 2048 else 16
        expected = [
            qkv._apply(y.view(width, k), *(op.packed for op in ops))
            for y in x.split(width)
        ]
        for got, parts in zip(test, zip(*expected, strict=True), strict=True):
            want = torch.cat(parts).view_as(got)
            checks.append((got.view(torch.int16) == want.view(torch.int16)).all())
    if not torch.stack(checks).all():
        raise RuntimeError(
            "BF16 projection changed output bits during graph preparation"
        )
