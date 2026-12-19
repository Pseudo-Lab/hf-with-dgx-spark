"""Project a shared Qwen4 expert once for 32, 64 or 128 linked positions.

The caller retains the original 16-row attention and state checkpoints.
Every route is selected independently and in original token order.
"""

import torch

from . import bf16_panel, front, gate_kv, moe, pairs, route, shared_down, small

WIDTHS = (32, 64, 128)
GATE = (16, 16, 1, 8)
DOWN = (16, 2, 8)


def _weights(op, packed, device):
    if type(packed) is not gate_kv.Tables:
        raise ValueError("Expected private Rust gate and router weights")
    tile = packed[op]
    if (
        type(tile) is not gate_kv.Rows
        or tile.tail != 256
        or tile.shape != (1, 1280, 2048)
    ):
        raise ValueError("Expected the shared expert and router")
    bf16_panel._tiles(tile, 1280 * 2048 // 64, device)
    down = op.shared_expert.down_proj.weight
    scalar = op.shared_expert_gate.weight
    if not (
        shared_down.valid(down, device, (2048, 512))
        and shared_down.valid(scalar, device, (1, 2048))
    ):
        raise ValueError("Expected shared expert down and gate weights")
    return tile, down, scalar


def _gate(tile, x, table):
    n = x.size(0)
    d, pack, outputs, warps = GATE
    data = pairs._pack_words(x, n, 2048, n, pack)
    if data.data_ptr() % (pack * 2):
        raise ValueError("Wrong shared gate input alignment")
    y = x.new_empty((n, 1024))
    p = x.new_empty((n, 256))
    _, functions, launch = tile.binding
    front._hit("linked_gate")
    launch(
        functions["linked_gate"],
        1280 // outputs * (n // d) // warps,
        warps * 32,
        data,
        tile.low,
        tile.high,
        tile.literals,
        table,
        y,
        p,
    )
    return y[:, :512] * y[:, 512:], p


def _down(tile, x, w):
    n = x.size(0)
    d, outputs, warps = DOWN
    y = x.new_empty((n, 2048))
    _, functions, launch = tile.binding
    front._hit("linked_down")
    launch(
        functions["linked_down"],
        2048 // outputs * (n // d) // warps,
        warps * 32,
        x,
        w,
        y,
    )
    return y


def prepare(op, flat, tables, packed):
    if not (
        flat.ndim == 2
        and flat.size(0) in WIDTHS
        and flat.is_cuda
        and flat.device.index == torch.cuda.current_device()
        and shared_down.valid(flat, flat.device, (flat.size(0), 2048))
        and shared_down.valid(tables[0], flat.device, (65536,))
    ):
        raise ValueError(
            "Expected 32, 64 or 128 contiguous BF16 MLP inputs and a full activation table"
        )
    tile, w, scalar = _weights(op, packed, flat.device)
    shared, logits = _gate(tile, flat, tables[0])
    values = _down(tile, shared, w)
    weights = small.shared(flat, scalar)
    gates, labels = route.select(
        torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    )
    return values, weights, gates, labels


def check_capture(runner, n):
    """Check all indirect indices and one real router before graph capture."""
    packed = getattr(runner, "gate_kv", None)
    if n not in WIDTHS or type(packed) is not gate_kv.Tables or not packed.ready():
        raise ValueError("Linked shared experts require a qualified gate table")
    layers = runner.text.layers
    flags = [
        bf16_panel._tags(_weights(layer.mlp, packed, runner.device)[0])
        for layer in layers
    ]
    if len(flags) != 40 or not torch.stack(flags).all():
        raise ValueError("Expected 40 in-range shared projections")
    x = torch.arange(n * 2048, device=runner.device)
    x = (((x * 13) % 1021 - 510) / 256).bfloat16().view(n, 2048)
    x[14::16].zero_()
    x[15::16] *= 2.0**-130
    op, tables = layers[0].mlp, runner.tables
    parts = [moe._prepare(op, v, tables, packed) for v in x.split(16)]
    got = prepare(op, x, tables, packed)
    # Comparing post-top-k is also necessary when a few logits are tied.
    for a, b in zip(got, zip(*parts, strict=True), strict=True):
        if not torch.equal(a.view(torch.uint8), torch.cat(b).view(torch.uint8)):
            raise RuntimeError("Linked shared expert or routing bits changed")
