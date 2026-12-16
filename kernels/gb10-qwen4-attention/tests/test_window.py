"""An ordered sequence of DeltaNet steps is not a batch of independent rows."""

import pytest
import torch


@pytest.mark.parametrize("width", [*range(1, 9), 16])
@torch.inference_mode()
def test_interval_matches_serial_state(gb10, kernel, width, same):
    device = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    # Separate tables make this a sensitive raw-address and head-index test.
    coeff = (
        torch.rand(256, 32, device=device),
        torch.randint(256, (65536,), device=device),
    )
    tables = gb10.gates.lookup(device)
    history = bf(1, 8192, 4)
    initial = torch.randn(1, 32, 128, 128, device=device)
    seed = initial.clone()
    old = history.clone()
    before = initial.clone()
    c = history.clone()
    weights = bf(8192, 1, 4)
    x = bf(width, 1, 8192)
    ab = bf(width, 2, 32)
    expected = []
    for j in range(width):
        f = gb10.conv._update(x[j : j + 1].transpose(1, 2), c, weights[:, 0], tables[0])
        q, k, v = [p.view(1, 1, -1, 128) for p in f.split((2048, 2048, 4096), 1)]
        a, b = ab[j].view(2, 1, 1, 32)
        y, before = gb10.delta._recurrent(
            q, k, v, a, b, before, coefficients=(*coeff, tables[1])
        )
        expected.append((c.clone(), before, y))
    if width <= 8:
        out, past = kernel.window.advance(
            x, ab, weights, history, initial, coeff, tables
        )
        assert len(past) == width - 1
        for j, (h, s, y) in enumerate(expected):
            actual_h, actual_s = (history, initial) if j == width - 1 else past[j]
            same(actual_h, h)
            same(actual_s, s)
            same(out[j].view_as(y), y)
    else:
        with pytest.raises(ValueError):
            kernel.window.advance(x, ab, weights, history, initial, coeff, tables)
        history = c
        out = torch.stack([y.reshape(32, 128) for _, _, y in expected])
    start = seed.clone()
    result, histories, records = kernel.window.advance(
        x, ab, weights, old, start, coeff, tables, defer=True
    )
    same(start, seed)
    same(old, history)
    same(result, out)
    assert records.numel() == width * 32 * 260
    for j, (h, s, _) in enumerate(expected):
        accepted = seed.clone()
        kernel.window.commit(accepted, records, j + 1)
        same(accepted, s)
        if j < width - 1:
            same(histories[j].view_as(h), h)
    for bad in (0, True, width + 1):
        with pytest.raises(ValueError):
            kernel.window.commit(start, records, bad)
    with pytest.raises(ValueError):
        kernel.window.advance(
            x, ab, weights, history.transpose(1, 2), initial, coeff, tables
        )
