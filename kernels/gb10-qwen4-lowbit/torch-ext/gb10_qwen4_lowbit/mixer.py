"""Exact hyper-connection projections across independent residual rows.

Only use checked Verbatim or symmetric INT8 matrices owned by the decoder. No
per-token reference path or change to the existing activation table.
"""

import torch

from . import front, hyper, lossless, symmetric
from .checks import _CAPTURING, supported

_DOWN = (1, 256, 8192)
_UP = (1, 8192, 256)
_WARPS = {8: (1, 1), 16: (1, 1), 32: (8, 2), 64: (4, 1), 128: (8, 4)}


def _layout(w, shape, device):
    if type(w) is symmetric.Symmetric:
        return (
            not w.training
            and w.shape == shape
            and shape in (_DOWN, _UP)
            and w.group == 128
            and w.bits == 8
            and getattr(w, "fragment_words", None) is True
            and getattr(w, "lane_words", None) is False
            and w.low.dtype == torch.int8
            and w.scale.dtype == torch.float16
            and w.low.shape == shape
            and w.scale.shape == (*shape[:-1], shape[-1] // 128)
            and all(
                t.device == device
                and t.is_contiguous()
                and not t.is_neg()
                and t.data_ptr() % 4 == 0
                for t in (w.low, w.scale)
            )
        )
    if not (
        type(w) is lossless.Verbatim
        and not w.training
        and w.shape == shape
        and shape in (_DOWN, _UP)
        and w.group == 128
        and w.bits == 12
        and getattr(w, "fragment_words", False) is True
        and not getattr(w, "lane_words", False)
        and w.literals is not None
    ):
        return False
    size = 8192 * 256
    side = w.literals.numel()
    return (
        side <= size
        and side % 128 == 0
        and all(
            t.device == device
            and t.dtype == dtype
            and t.shape == (n,)
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 4 == 0
            for t, dtype, n in (
                (w.low, torch.uint8, size),
                (w.high, torch.int32, size // 8),
                (w.tags, torch.int32, size // 128),
                (w.literals, torch.uint8, side),
            )
        )
    )


def _tags(w):
    if type(w) is symmetric.Symmetric:
        return (torch.isfinite(w.scale) & (w.scale > 0)).all()
    # One negative tag per literal row. Check the range before capture.
    return ((w.tags >= -(w.literals.numel() // 128)) & (w.tags < 128)).all()


def ready(runner):
    from .dense import PackedLinear

    if (
        runner.front is None
        or not supported(runner.device)
        or len(runner.text.layers) != 40
    ):
        raise ValueError("Use a compatible Qwen4 decoder on a qualified GB10")
    paths = [
        p
        for layer in runner.text.layers
        for p in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
    ]
    paths.append(runner.text.hyper_connection_mixer)
    valid = []
    kind = None
    for path in paths:
        for op, shape in (
            (path.input_mix_weight_down, _DOWN),
            (path.input_mix_weight_up, _UP),
        ):
            if not (
                type(op) is PackedLinear
                and not op.training
                and _layout(op.packed, shape, runner.device)
                and kind in (None, type(op.packed))
                and op._signature() == op._storage
            ):
                raise ValueError(
                    "Expected 81 mixer pairs in the same lossless or INT8 format"
                )
            kind = type(op.packed)
            valid.append(_tags(op.packed))
    if not torch.stack(valid).all().item():
        raise ValueError("Invalid mixer literal tag or signed-byte scale")


def _project(binding, x, w):
    """One K256 result or all 43 rounded K192 partials, including the tail."""
    n = x.size(0)
    if not (
        binding is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.size(1) == 1
        and 1 <= n <= 128
        and x.size(2) in (256, 8192)
        and x.is_contiguous()
        and not x.is_neg()
        and x.data_ptr() % 4 == 0
        and _layout(w, _DOWN if x.size(2) == 8192 else _UP, x.device)
    ):
        raise ValueError(
            "Expected 1..128 aligned BF16 rows and their lossless or INT8 mixer"
        )
    down = x.size(2) == 8192
    width = max(8, 1 << (n - 1).bit_length())
    if 16 < n < width:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, width - n))
    m, slots = (256, 43) if down else (8192, 1)
    out = x.new_empty((n if n <= 16 else width, slots, m))
    warps = _WARPS[width][0 if down else 1]
    name = f"mixer_down{width}" if down else f"mixer_up{min(width, 64)}"
    if type(w) is symmetric.Symmetric:
        name = name.replace("mixer_", "mixer_i8_")
        planes = (w.low, w.scale)
    else:
        planes = (w.low, w.high, w.tags, w.literals)
    front._launch(
        binding[1][name],
        m // (16 * warps),
        warps * 32,
        x,
        *planes,
        out,
        rows=slots if down else (2 if width == 128 else 1),
        control=n if n <= 16 else None,
    )
    if _CAPTURING.get():
        front._hit(name)
    return out[:n]


def project(binding, x, op, table):
    parts = _project(binding, x, op.input_mix_weight_down.packed)
    inner = x.new_empty((x.size(0), 1, 256))
    hyper._activation[(8 * x.size(0),)](
        parts, inner, table, num_warps=1, enable_fp_fusion=False
    )
    return _project(binding, inner, op.input_mix_weight_up.packed)
