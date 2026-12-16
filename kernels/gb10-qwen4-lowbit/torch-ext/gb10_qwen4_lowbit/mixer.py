"""Exact hyper-connection projections across independent residual rows.

Only use private, checked Verbatim matrices owned by the decoder. No
per-token reference path or change to the existing activation table.
"""

import torch

from . import front, hyper, lossless
from .checks import _CAPTURING, supported

_DOWN = (1, 256, 8192)
_UP = (1, 8192, 256)
_WARPS = {32: (8, 2), 64: (4, 1), 128: (8, 4)}


def _layout(w, shape, device):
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
    # One negative tag per literal row. Check the range before capture.
    return ((w.tags >= -(w.literals.numel() // 128)) & (w.tags < 128)).all()


def ready(runner):
    from .dense import PackedLinear

    if (
        runner.front is None
        or not supported(runner.device)
        or len(runner.text.layers) != 40
    ):
        raise ValueError("Use the lossless Qwen4 decoder on a qualified GB10")
    paths = [
        p
        for layer in runner.text.layers
        for p in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
    ]
    paths.append(runner.text.hyper_connection_mixer)
    valid = []
    for path in paths:
        for op, shape in (
            (path.input_mix_weight_down, _DOWN),
            (path.input_mix_weight_up, _UP),
        ):
            if not (
                type(op) is PackedLinear
                and not op.training
                and _layout(op.packed, shape, runner.device)
                and op._signature() == op._storage
            ):
                raise ValueError(
                    "Expected 81 pairs of original lossless mixer projections"
                )
            valid.append(_tags(op.packed))
    if not torch.stack(valid).all().item():
        raise ValueError("Invalid lossless mixer literal tag")


def _project(binding, x, w):
    """One K256 result or all 43 rounded K192 partials, including the tail."""
    n = x.size(0)
    if not (
        binding is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.size(1) == 1
        and 17 <= n <= 128
        and x.size(2) in (256, 8192)
        and x.is_contiguous()
        and not x.is_neg()
        and x.data_ptr() % 4 == 0
        and _layout(w, _DOWN if x.size(2) == 8192 else _UP, x.device)
    ):
        raise ValueError("Expected 17..128 aligned BF16 rows and their lossless mixer")
    down = x.size(2) == 8192
    width = 1 << (n - 1).bit_length()
    if width != n:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, width - n))
    m, slots = (256, 43) if down else (8192, 1)
    out = x.new_empty((width, slots, m))
    warps = _WARPS[width][0 if down else 1]
    name = f"mixer_down{width}" if down else f"mixer_up{min(width, 64)}"
    front._launch(
        binding[1][name],
        m // (16 * warps),
        warps * 32,
        x,
        w.low,
        w.high,
        w.tags,
        w.literals,
        out,
        rows=slots if down else (2 if width == 128 else 1),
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
