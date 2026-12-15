"""One real position per private GQA row, including every boundary phase."""

from types import SimpleNamespace

import pytest
import torch


def data(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def norm(width):
    return SimpleNamespace(weight=data(width))


@pytest.mark.parametrize("n", range(2, 9))
@torch.inference_mode()
def test_independent_append(kernel, gb10, same, n):
    layer = SimpleNamespace(
        q_norm=norm(256),
        k_norm=norm(256),
        indexer=SimpleNamespace(k_layernorm=norm(128)),
    )
    pos0 = [2044, 1, 2, 3, 127, 257, 511, 1026][:n]
    positions = torch.tensor(pos0, device="cuda")
    serial = [kernel.bounded.Prefix(positions.device) for _ in pos0]
    slots = [kernel.bounded.Prefix(positions.device) for _ in pos0]
    fields = ("keys", "values", "groups", "tail")
    for a, b, length in zip(serial, slots, pos0, strict=True):
        for field in fields:
            x = getattr(a, field)
            x.normal_()
            if field == "tail":
                x[:, length % 4 :] = 0.0
            getattr(b, field).copy_(x)
    batched = kernel.independent.Group(slots)
    for _ in range(4):
        q, kv, ix = data(n, 1, 8192), data(n, 1024), data(n, 128)
        kv[::2, 0] = -0.0
        ix[:, ::4] = -0.0
        ix[:, 1::4] = 0.0
        angles = data(n, 1, 64), data(n, 1, 64)
        result = batched.append(layer, q, kv, ix, angles, positions)
        for j, (control, slot) in enumerate(zip(serial, slots, strict=True)):
            idx = slice(j, j + 1)
            z, _, _ = kernel.causal.append(
                control,
                layer,
                q[idx],
                kv[idx],
                ix[idx],
                tuple(a[idx] for a in angles),
                positions[idx],
            )
            same(z, result[idx])
            for field in fields:
                same(getattr(slot, field), getattr(control, field))
        positions.add_(1)
    # Validation happens before any possible read or write.
    with pytest.raises(ValueError):
        batched.append(layer, q, kv, ix, angles, positions.int())
    with pytest.raises(ValueError):
        batched.append(layer, q, kv, ix[:, 1:], angles, positions)
    with pytest.raises(ValueError):
        kernel.independent.Group([slots[0]] * n)
    with pytest.raises(ValueError):
        kernel.independent.Group(
            [slots[0], kernel.bounded.Prefix(positions.device, 4096)]
        )
