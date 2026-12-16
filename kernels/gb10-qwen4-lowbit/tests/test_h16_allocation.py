"""Independent checks of Gaussian moments, interaction terms and exact budgeting."""

import itertools
from copy import deepcopy
from math import sqrt

import pytest
import torch

import budgets
import h16_allocation_check as check
import h16_distortion as proxy


def quadrature(up, down, prior):
    # A three-node rule per axis integrates all degree-four polynomials.
    points = torch.tensor(
        list(itertools.product((-sqrt(3), 0.0, sqrt(3)), repeat=prior.size(1))),
        dtype=torch.double,
    )
    weights = torch.where(points == 0, 4, 1).prod(1).double() / 6 ** prior.size(1)

    def responses(u, d):
        x = (points * prior[:, None]) @ u.transpose(1, 2)
        a, b = x.chunk(2, -1)
        return (a * b)[:, :, None] * d[:, None]

    def norm(z):
        return (z.square().sum((-1, -2)) * weights).sum(-1)

    y = responses(up[0], down[0])
    return torch.stack(
        [norm(y - responses(x, d)) / norm(y) for x in up[1:] for d in down[1:]], 1
    )


def test_fourth_moment():
    rng = torch.Generator().manual_seed(93)

    def draw(shape):
        return torch.randn(shape, generator=rng, dtype=torch.double)

    u = [draw((2, 6, 4)) for _ in range(3)]
    d = [draw((2, 5, 3)) for _ in range(3)]
    p = draw((2, 4)).abs()
    value = proxy.distortions(u, d, p)
    torch.testing.assert_close(value, quadrature(u, d, p), atol=1e-12, rtol=1e-12)
    # A sign change in the gate only is exactly cancelled by negating down.
    other = u[0].clone()
    other[:, :3].neg_()
    exact = proxy.distortions([u[0], u[0], other], [d[0], d[0], -d[0]], p)
    assert proxy.integers(exact, 1000) == [[0, 4000, 4000, 0]] * 2
    with pytest.raises(ValueError):
        proxy.distortions(u, d, p[:1])
    with pytest.raises(ValueError):
        proxy.integers(proxy.distortions(u, d, p * 0), check.SCALE)


def test_independent_enumeration():
    costs = [(100, 84, 94, 20), (3, 5, 1, 9), (7, 7, 7, 7), (18, 9, 9, 1)]
    all_plans = list(itertools.product(range(4), repeat=len(costs)))
    values = check.frontier(costs)
    for k in range(13):
        assert values[k] == min(
            (sum(s[m] for s, m in zip(costs, mask, strict=True)), mask)
            for mask in all_plans
            if sum(mask) == k
        )
    with pytest.raises(ValueError):
        check.frontier([(0, 0, True, 0)])


def test_byte_limit():
    assert check.capacity(check.LIMIT) == 52
    assert budgets.parity_storage(3, 0, 52)["resident_model_bytes"] == 26_216_389_664
    for k in range(121):
        size = budgets.parity_storage(3, 0, k)["resident_model_bytes"]
        assert check.capacity(size) == k
        if k:
            assert check.capacity(size - 1) == k - 1
        even = check.uniform(k)
        assert sum(even) == k and len(even) == 40
        assert sorted(check.matched(even)) == sorted(even)
    with pytest.raises(ValueError):
        check.capacity(0)
    assert len(check.report([(4, 2, 3, 1)] * 40).splitlines()) == 122


def test_malformed_row():
    control = {
        "rows": [
            {
                "input_sha256": "a",
                "prior": [0, "b"],
                "old_vs_cache": {"base": [0, "c"]},
                "shard": {"decoded": "d"},
            }
        ]
        * 2
    }
    row = {
        "layer": 0,
        "index": 19,
        "sample": [["a", "c", "d"]] * 2,
        "prior": "b",
        "weights": ["0" * 64] * 2,
        "experts": [[1, 2, 3, 4] for _ in range(256)],
    }
    assert check.aggregate(row, 0, control) == [256, 512, 768, 1024]
    for key, value in (
        ("layer", False),
        ("index", 17),
        ("prior", "a"),
        ("sample", row["sample"][::-1][:1]),
        ("experts", row["experts"][:-1]),
    ):
        with pytest.raises(ValueError):
            check.aggregate(dict(row, **{key: value}), 0, control)
    broken = deepcopy(row)
    broken["experts"][200][3] = -1
    with pytest.raises(ValueError):
        check.aggregate(broken, 0, control)
