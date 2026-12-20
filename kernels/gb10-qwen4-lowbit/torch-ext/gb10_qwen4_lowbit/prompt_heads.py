"""Long GB10 prompt heads, with a per-decoder, per-length BLAS order check."""

import torch
from torch.nn import functional as F

from . import checks, dense, refine


def _run(binding, x, w, g, table):
    n = x.size(1)
    dev = x.device
    if not 6145 <= n <= 32768 or not checks.supported(dev):
        raise ValueError("Use a qualified GB10 prompt of 6145..32768 tokens")
    bf = torch.bfloat16
    refine._tensor(x, (1, n, 8192), bf, dev, 16)
    refine._tensor(w, (256, 8192), bf, dev, 16)
    refine._tensor(g, (4, 8192), bf, dev, 16)
    refine._tensor(table, (65536,), bf, dev, 2)
    inner = x.new_empty((1, n, 256))
    inject = x.new_empty((1, n, 4))
    _, functions, launch = binding
    launch(
        functions["prompt_heads"],
        2,
        128,
        x,
        w,
        g,
        table,
        inner,
        inject,
        rows=(n + 31) // 32,
        control=n,
    )
    return inner, inject


def _probe(binding, dev, table, n):
    """Check both GEMMs at the actual dispatch size using only synthetic data."""
    rng = torch.Generator(device=dev).manual_seed(6117 + n)

    def sample(*shape):
        return torch.randn(shape, generator=rng, device=dev, dtype=torch.bfloat16)

    x = sample(1, n, 8192)
    w = sample(256, 8192) * 0.017
    g = sample(4, 8192) * 0.005
    x[:, 0].fill_(-0.0)
    x[:, 1].mul_(2.0**-127)
    x[:, 2].mul_(2.0**90)
    x[:, 3, ::2].mul_(128)
    expected = F.silu(F.linear(x, w) / 4), F.linear(x, g)
    result = _run(binding, x, w, g, table)
    return all(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(expected, result, strict=True)
    )


def project(runner, op, norm, verdicts, calls):
    """Keep unsupported inputs and BLAS variants on the ordinary path."""
    n = norm.size(1)
    down = op.input_mix_weight_down
    gate = op.block_inject_weight
    if (
        not 6145 <= n <= 32768
        or gate is None
        or type(gate) is not torch.nn.Linear
        or gate.bias is not None
        or type(down) is not dense.PackedLinear
        or down.in_features != 8192
        or down.out_features != 256
        or down._signature() != down._storage
        or any(
            layer.training
            or "forward" in vars(layer)
            or layer._forward_hooks
            or layer._forward_pre_hooks
            for layer in (down, gate)
        )
        or not checks.supported(norm.device)
    ):
        return None
    table = runner.tables[0]
    if n not in verdicts:
        verdicts[n] = _probe(runner.front, norm.device, table, n)
        calls["heads_probes"] += 1
    if not verdicts[n]:
        calls["heads_fallback"] += 1
        return None
    matrix = getattr(down, "_gb10_prompt_weight", None)
    if matrix is None:
        matrix = dense.unpack(down.packed).view(256, 8192)
    out = _run(runner.front, norm, matrix, gate.weight, table)
    calls["prompt_heads"] += 1
    return out
