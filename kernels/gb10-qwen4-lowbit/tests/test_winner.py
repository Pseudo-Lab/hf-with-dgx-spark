"""Exercise tie-breaking, signed zero, escapes and the full-candidate fallback."""

import pytest
import torch

EOS = (248044, 248046)


def check(lanes, label, proj, x, promised=None):
    m = 248320
    d = x.size(0)
    scores = lanes.gemv(x, proj.w).view(d, m)
    est, radius = proj.filter(x)
    fallback = ~(x.abs() <= 2**32).all(-1)
    permit = ~fallback
    lo = (est - radius).bfloat16()
    hi = (est + radius).bfloat16()
    assert ((scores[permit] <= hi[permit]) & (lo[permit] <= scores[permit])).all()
    assert torch.isposinf(radius[fallback]).all()
    kept, count = proj.masked(x)
    kept = kept.view(d, m)
    # Outside the range the reranking path must have evaluated all rows.
    populated = (kept != -torch.inf) | fallback[:, None]
    assert int(count) == int(populated.sum()), (count, populated.sum())

    def bits(v):
        return v.contiguous().view(torch.int16)

    assert torch.equal(bits(scores[populated]), bits(kept[populated])), label
    n = 0
    for fixed in (False, True):
        a = scores.float()
        b = kept.float()
        if fixed:
            a[:, list(EOS)] = -torch.inf
            b[:, list(EOS)] = -torch.inf
        assert torch.equal(a.argmax(-1), b.argmax(-1))
        if promised is not None:
            assert a.argmax(-1).tolist() == promised[int(fixed)], (
                a.argmax(-1),
                promised,
            )
        if not fixed:
            n = (a == a.max(-1, keepdim=True).values).sum(-1).max().item()
    if label == "range":
        assert n == m


@pytest.mark.parametrize("four", [False, True])
def test_worst_case(gb10, four):
    lanes, lossless = gb10.lanes, gb10.lossless
    torch.manual_seed(113981)
    data = torch.randn((248320, 2048), device="cuda", dtype=torch.bfloat16) * 0.02
    data[::103, ::32] *= 2.0**-30
    data[::29, 0] = -0.0
    data[128:130, 0] = 32
    data[10:12, 1] = 16
    data[20, 1] = 16
    data[list(EOS), 1] = 32
    data[13, 2] = 16
    data[EOS[1], 2] = 32
    data[123, 3] = 65536
    data[123, 4] = -65536
    data[500:560, :] = data[499]
    data[256] = 0
    data[512] = 1e-36
    w = lossless.encode(data.view(97, 2560, 2048))
    lanes.transform(w)
    assert torch.equal(
        lanes.restore(w).view(torch.int16).reshape_as(data), data.view(torch.int16)
    )
    gain = data[:4].flatten().clone() if four else None
    p = gb10.winner.Index(w, gain=gain)
    assert p.nbytes == (271173632 if four else 335728640)
    if four:
        expected = (gain.float() + 1).view(4, -1).square().mean(0).sqrt()
        rows = torch.argsort(expected, descending=True, stable=True).int()
        assert p.order.dtype == torch.int32 and torch.equal(p.order, rows)
        assert p.order.sort().values.tolist() == list(range(2048))
    with pytest.raises(ValueError):
        p.filter(data[:9])
    with pytest.raises(ValueError):
        p.filter(data[:1].float())
    with pytest.raises(ValueError):
        p.filter(data[:1, ::2])
    with pytest.raises(ValueError):
        p.filter(data[:1].cpu())
    with pytest.raises(ValueError):
        p.filter(data[:2].T.contiguous().T)

    def verify(*args):
        check(gb10.lanes, *args)

    x = data.new_zeros((3, 2048))
    x[:, :3].fill_diagonal_(1)
    verify("ties", p, x, ([128, EOS[0], EOS[1]], [128, 10, 13]))
    for d in range(1, 9):
        x = data.new_empty((d, 2048)).normal_()
        verify("random", p, x)
    x = data.new_zeros((4, 2048))
    x[0] = -0.0
    x[1, 0] = 2.0**-133
    x[2] = 1e-19
    x[3, 8] = 2.0**32
    verify("range", p, x)
    x = data.new_zeros((4, 2048))
    x[:, 3] = torch.tensor(
        [torch.inf, -torch.inf, torch.nan, 2.0**33],
        device="cuda",
        dtype=torch.bfloat16,
    )
    verify("nonfinite", p, x)
    x = data.new_zeros((2, 2048))
    x[:, 3:5] = 2**32
    x[1, 3] = -(2**32)
    verify("cancel", p, x)
    x = data.new_empty((3, 2048)).normal_()
    x[0, ::64] = 2**32
    x[1] *= 1e-32
    x[2, :256] *= 1e-8
    verify("mixed", p, x)


def test_group_order_contract(gb10):
    import importlib

    grouped = importlib.import_module(gb10.__name__ + ".grouped_head")
    raw = torch.zeros(8192, dtype=torch.bfloat16, device="cuda")
    original = torch.arange(2048, device=raw.device, dtype=torch.int32)
    assert torch.equal(grouped.permutation(raw, raw.device), original)
    for v in (
        raw.float(),
        raw[:1],
        raw.view(4, -1),
        raw.cpu(),
        torch._neg_view(raw),
        None,
    ):
        with pytest.raises(ValueError):
            grouped.permutation(v, raw.device)
    for number in (torch.nan, torch.inf):
        raw[0] = number
        with pytest.raises(ValueError):
            grouped.permutation(raw, raw.device)


def test_four_index_invalidation(gb10):
    raw = torch.zeros((97, 2560, 2048), device="cuda", dtype=torch.bfloat16)
    w = gb10.lossless.encode(raw)
    gb10.lanes.transform(w)
    s = gb10.winner.Screen(w, gain=raw.flatten()[:8192])
    assert s.ready()
    s.index.order[0].copy_(s.index.order[1])
    assert not s.ready()
