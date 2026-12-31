"""Each hidden expert activation and sorted BF16 result must match the 64-row path."""

from contextlib import nullcontext

import pytest
import torch
from test_exponent_stage import pair, routes
from test_staged_prefill import _fused_pair, _routes, activations


def test_geometry(kernel):
    k = kernel.kernels
    for n in (True, 64.0, 0, 32, 80, 129):
        with pytest.raises(ValueError):
            k._RowTiles(n, 128)
        with pytest.raises(ValueError):
            k._RowTiles(96, n)
        with pytest.raises(ValueError):
            k._long_name(n)
    assert k._long_name(k._RowTiles(64, 96)) == "long"
    assert k._long_name(k._RowTiles(64, 96), True) == "rows96"
    with pytest.raises(ValueError):
        k._extended_schedule(None, tiles=(128, 128))


@pytest.mark.parametrize("n", [81, 97, 128, 257, 8192, 8193, 24577, 32768])
@pytest.mark.parametrize("fmt", ["bf16", "w3"])
def test_wide(gb10, same, n, fmt):
    k = gb10.kernels
    f = gb10.front
    if fmt == "bf16":
        stage, dev, binding, up, down, act, gate = pair(gb10)
        labels = routes(dev, n)
        ctx = nullcontext()
    else:
        dev, binding, cols, up, down, act, gate = _fused_pair(gb10)
        labels = _routes(n, dev)
        ctx = f._staged_prefill(cols, gate=gate)
    src = activations(n, 2048, dev)

    def project(x, index, plan):
        if fmt == "bf16":
            y = stage._project(binding, x, up, index, plan, gate)
            z = stage._project(binding, y, down, index, plan, gate)
        else:
            y, _ = f._gate_up(binding, x, index, plan, up, gate, act)
            z = k.grouped(y, down, plan)
        return y, z

    ref_idx, control = (
        k._extended_schedule(labels) if n > 8192 else k.schedule(labels, checked=True)
    )
    trials = 3 if n == 257 else 1
    with f.active(binding, labels[:, 0][None]), ctx:
        for trial in range(trials):
            if trial == 1:
                src.normal_().mul_(torch.finfo(torch.bfloat16).tiny)
            if trial == 2:
                src[0].fill_(float("nan"))
                src[1].fill_(float("inf"))
                src[2].fill_(-0.0)
            expected, full = project(src, ref_idx, control)
            for a, b in ((96, 96), (128, 128), (64, 96), (128, 64), (96, 128)):
                if a != b and (trial != 0 or n != 257):
                    continue
                policy = k._RowTiles(a, b)
                index, plan = k._extended_schedule(labels, tiles=policy)
                same(ref_idx, index)
                same(control[0], plan[0])
                assert plan[2][:4] == control[2][:4] and plan[2][6:] == control[2][6:]
                assert plan[4] is policy
                if n == 24577 and a == 96:
                    assert any(
                        int((plan[1][j][: plan[2][j]] >> 21).max()) & 1 for j in (4, 5)
                    )
                with f.observe() as calls:
                    y, z = project(src, index, plan)
                suffix = "exp" if fmt == "bf16" else "w3"
                for side, width in (("up", a), ("down", b)):
                    section = f"rows{width}" if width != 64 else "fused_long"
                    assert calls.count(f"{suffix}_{section}_{side}") == 1
                same(y, expected)
                same(z, full)
                del y, z
            del expected, full


def test_invalid(gb10):
    k = gb10.kernels
    ids = torch.arange(8, device="cuda").repeat(257, 1)
    tiles = k._RowTiles(96, 128)
    for invalid in (ids[:12], ids[:, ::2], ids.int(), ids[:, 0:1].expand(-1, 8)):
        with pytest.raises(ValueError):
            k._extended_schedule(invalid, tiles=tiles)
    for bad in (-1, 256, 2**32 + 7):
        fake = ids.clone()
        fake[-1, -1] = bad
        with pytest.raises(ValueError):
            k._extended_schedule(fake, tiles=tiles)
    with pytest.raises(ValueError):
        k._extended_schedule(torch.zeros_like(ids), tiles=tiles)
