"""Validate the actual W3 convention and the uncentered fourth moment."""

import itertools
from pathlib import Path

import pytest
import torch


@pytest.fixture
def f(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    import expert_moments

    return expert_moments


def test_exact_product_moment(f):
    # A three-node rule for N(0,1) integrates a quartic exactly.
    rng = torch.Generator().manual_seed(873)
    a, b, x, y = [
        torch.randn(h, 3, generator=rng, dtype=torch.float64) for h in (4, 4, 5, 5)
    ]
    exact = torch.zeros(4, 5, dtype=torch.float64)
    for point in itertools.product((-1, 0, 1), repeat=3):
        z = torch.tensor(point, dtype=torch.double) * (3**0.5)
        p = (1 / 6) ** (3 - point.count(0)) * (2 / 3) ** point.count(0)
        exact += p * torch.outer((a @ z) * (b @ z), (x @ z) * (y @ z))
    torch.testing.assert_close(f.cross(a, b, x, y), exact, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(f.cross(x, y, a, b), exact.T, atol=1e-12, rtol=1e-12)


def test_self(f):
    rng = torch.Generator().manual_seed(14)
    up = torch.randn(16, 12, generator=rng)
    d = torch.randn(4, 8, generator=rng)
    terms = f.prior(up, up, d, torch.ones(12))
    ref, own, dot = f.energy(terms, d)
    torch.testing.assert_close(ref, own)
    torch.testing.assert_close(ref, dot)
    for a in (
        f.fit_blocks(terms, d, group=2),
        f.fit_row(terms, d),
        f.fit_columns(terms, d),
    ):
        torch.testing.assert_close(a, torch.ones_like(a))
    with pytest.raises(ValueError):
        f.prior(up, up, d.T, torch.ones(12))
    for g in (0, 3, 8.0, True):
        with pytest.raises(ValueError):
            f.fit_blocks(terms, d, group=g)


def test_rows_and_columns(f):
    d = torch.tensor([[4.0, 2.0, 2.0, 1.0], [1.0, 1.0, 5.0, 3.0]], dtype=torch.double)
    gram = torch.eye(4, dtype=torch.double)
    for name in ("row", "column", "block"):
        corr = {
            "row": [[1.1], [0.9]],
            "column": [1.1, 0.95, 0.92, 1.04],
            "block": [[1.08, 1.08, 0.91, 0.91], [0.96, 0.96, 1.01, 1.01]],
        }[name]
        want = d * torch.tensor(corr, dtype=torch.double)
        items = (want.square().sum(-1), want, gram)
        got = {
            "row": f.fit_row(items, d),
            "column": f.fit_columns(items, d),
            "block": f.fit_blocks(items, d, group=2).repeat_interleave(2, dim=1),
        }[name]
        torch.testing.assert_close(got * d, want, rtol=2e-6, atol=1e-6)
    zero = (torch.zeros(2, dtype=torch.double), d * 0, gram)
    for a in (
        f.fit_blocks(zero, d * 0, group=2),
        f.fit_row(zero, d * 0),
        f.fit_columns(zero, d * 0),
    ):
        torch.testing.assert_close(a, torch.ones_like(a))


def test_decode(f):
    low = torch.zeros(2048, 64, dtype=torch.int16)
    high = torch.zeros(2048, 32, dtype=torch.int16)
    # The two final digits on path 0 are 5 and 6. The first digit
    # of that path is 3. High bits are stored in separate bytes.
    low[0, 15] = 1 | (2 << 2)
    high.view(torch.uint8)[0, 15] = 3
    low[0, 0] = 3
    book = torch.arange(2048).half().view(1024, 2)
    out = f.decode({"low": low, "high": high, "bias": book})
    assert out.shape == (2048, 512)
    assert out[0, 0] == 2 * (3 * 16 + ((5 + 6 * 8) >> 2))
    assert out[0, 1] == out[0, 0] + 1 and out[0, 2] == out[0, 128] == 0
    assert out[0, 120] == 2 * (5 + 6 * 8) * 16
    with pytest.raises(ValueError):
        f.decode({"low": low, "high": high, "bias": book.float()})
    with pytest.raises(ValueError):
        f.render(out, torch.zeros(2048, 4), torch.ones(512))
