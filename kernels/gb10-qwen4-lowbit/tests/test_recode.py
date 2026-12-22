"""Independent checks of the W3 path selection after H16 reconstruction."""

import importlib
from unittest.mock import patch

import pytest
import torch


def module(api):
    return importlib.import_module(api.__name__ + ".recode")


def test_subset_costs(kernel):
    r = module(kernel)
    g = torch.Generator().manual_seed(1373)
    x = torch.randn(244, 4, 32, generator=g).bfloat16()
    p = torch.rand(x.shape, generator=g)
    p[0].zero_()
    a = torch.randn(x.shape, generator=g).bfloat16()
    b = torch.randn(x.shape, generator=g).bfloat16()
    b[1] = a[1]
    x[2] = b[2]
    b[3, 0, 0] = float("nan")
    actual = r._choose(x, p, a, b)
    assert not actual[:2].any()
    assert actual[2].all() and not actual[3, 0]
    best = ((a.double() - x.double()) * p).square().sum((1, 2))
    original = (a.double() - x.double()).square().sum((1, 2))
    want = torch.zeros_like(actual)
    for mask in range(1, 16):
        trial = a.clone().view(-1, 16, 4, 2)
        for j in range(4):
            if mask & (1 << j):
                trial[:, :, j] = b.view(-1, 16, 4, 2)[:, :, j]
        e = trial.view_as(x).double() - x.double()
        cost = (e * p).square().sum((1, 2))
        use = (e.square().sum((1, 2)) <= original) & (cost < best)
        best[use] = cost[use]
        want[use] = torch.tensor([bool(mask & (1 << j)) for j in range(4)])
    assert torch.equal(actual, want)


def test_packed_path_identity(kernel):
    r = module(kernel)
    g = torch.Generator().manual_seed(9013)
    z = kernel.trellis.Expert((1, 16, 512), 3, 128, torch.device("cpu"), cyclic=True)
    symbols = torch.randint(8, (256, 32), dtype=torch.int32, generator=g)
    a, b = r._pack(symbols)
    z.low.copy_(a.reshape_as(z.low))
    z.high.copy_(b.reshape_as(z.high))
    # Compute the three-symbol address explicitly, including both wrap points.
    values = kernel.trellis._book(3, "cpu")
    prev = (symbols.roll(2, 1) * 8 + symbols.roll(1, 1)) & 15
    ref = values[prev * 8 + symbols].float().view(-1, 4, 16, 2).transpose(1, 2)
    got = kernel.polish._levels(z, slice(None))
    assert torch.equal(got, ref.reshape_as(got))


def test_new_codes(gb10):
    api = gb10
    r = module(api)
    g = torch.Generator(device="cuda").manual_seed(193)
    size = (2, 16, 512)
    raw = api.trellis.Expert(size, 3, 128, torch.device("cuda", 0), cyclic=True)
    raw.low.random_(-32768, 32768, generator=g)
    raw.high.random_(-32768, 32768, generator=g)
    raw.scale.fill_(0.25)
    raw.scale[:, ::2].neg_()
    raw.scale[0, 0] = 0
    raw.column.fill_(0.5)
    original = r.parity.Coded.empty(raw, "h16")
    original.code.random_(-(2**31), 2**31, generator=g)
    saved = {k: t.clone() for k, t in original.named_buffers()}
    y = original.reference()
    x = (
        y.float() * 0.8 + torch.randn(size, device="cuda", generator=g) * 0.035
    ).bfloat16()
    p = torch.rand(2, 512, device="cuda", generator=g)
    result = r.recode_h16(x, p, original)
    again = r.recode_h16(x, p, original)
    assert result.nbytes == original.nbytes
    for k, t in original.named_buffers():
        assert torch.equal(saved[k], t)
        other = dict(result.named_buffers())[k]
        assert torch.equal(other, dict(again.named_buffers())[k])
        if k not in ("base.low", "base.high"):
            assert torch.equal(other, t)
    z = result.reference()
    expected = api.polish._accept(x, p[:, None].expand_as(x), y, z)
    changed = (y.view(torch.int16) != z.view(torch.int16)).view(-1, 128).any(1)
    assert expected.any() and torch.equal(expected, changed)
    assert torch.equal(result.restore().view(torch.int16), z.view(torch.int16))
    assert torch.equal(
        api.kernels.unpack(result).view(torch.int16), z.view(torch.int16)
    )
    with patch.object(r.ring, "encode", wraps=r.ring.encode) as search:
        again = r.recode_h16(y, p, original)
    for k, t in again.named_buffers():
        assert torch.equal(t, saved[k])
    assert all(call.kwargs["correction"] is not None for call in search.call_args_list)
    raw.bias[0, 0] += 1
    with pytest.raises(ValueError, match="dictionary"):
        r.recode_h16(x, p, original)


@pytest.mark.parametrize(
    "kwargs",
    [{"mode": "unknown"}, {"mode": None}, {"residual": 0}, {"residual": "yes"}],
)
def test_reject_invalid_options(kernel, kwargs):
    with pytest.raises(ValueError, match="scoring"):
        kernel.recode_h16(None, None, None, **kwargs)


def test_evidence_mutations(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from h16_recode_check import COUNTS, movement

    before = {
        "weighted_sse": 2.0,
        "sse": 3.0,
        "decoded": "a",
        "buffers": {"base.low": "1", "base.high": "2", "code": "3", "base.scale": "4"},
    }
    after = dict(
        before,
        weighted_sse=1.0,
        decoded="b",
        buffers={**before["buffers"], "base.low": "0"},
    )
    counts = dict.fromkeys(COUNTS, 0)
    counts.update(panels=2, improved=1, changed=2, paths=1, symbols=2, recoded=1, low=1)
    movement(before, after, counts, 2, "only")
    for key, change in (
        ("panels", 3),
        ("improved", False),
        ("plain_improved", 1),
        ("changed", 129),
        ("recoded", 0),
        ("recoded", 2),
        ("symbols", 33),
        ("paths", 0),
        ("paths", 5),
        ("low", 0),
        ("high", 1),
        ("scale", 1),
        ("gain", 1),
        ("signs", 1),
    ):
        with pytest.raises(ValueError):
            movement(before, after, {**counts, key: change}, 2, "only")
    with pytest.raises(ValueError, match="control"):
        movement(before, after, counts, 2, "fixed")
    for bad in (
        {"sse": 4},
        {"weighted_sse": 2},
        {"decoded": "a"},
        {"buffers": before["buffers"]},
    ):
        with pytest.raises(ValueError):
            movement(before, {**after, **bad}, counts, 2, "only")
    with pytest.raises(ValueError, match="correction"):
        movement(
            before,
            dict(after, buffers={**after["buffers"], "code": "5"}),
            dict(counts, gain=1),
            2,
            "only",
        )
