"""A small exact quadrature and independent enumeration of layer budgets."""

import itertools
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import budgets
import moment_costs
import plans


def test_channel_proxy_without_sampling():
    # The 3-point Gaussian rule integrates every 1D polynomial through degree
    # five. Its Cartesian product integrates all fourth degree cross terms.
    points = ((0.0, 2 / 3), (-math.sqrt(3), 1 / 6), (math.sqrt(3), 1 / 6))
    four = torch.tensor(
        [[1, 4, 3], [2, -1, 2], [1, -5, -1.5], [3, 2, 5]], dtype=torch.float64
    )
    expected = 0.0
    for row in itertools.product(points, repeat=3):
        z = torch.tensor([q[0] for q in row], dtype=torch.float64)
        expected += float((four @ z).prod()) * math.prod(q[1] for q in row)
    assert float(moment_costs.components(*four)) == pytest.approx(expected, abs=1e-10)
    x = four[:2].float().view(1, 2, 3)
    h = four[2:].float().view(1, 2, 3)
    a = moment_costs.terms(x, x, torch.ones(1, 3))
    b = moment_costs.down(h, h)
    assert moment_costs.ratio(a, b) == 0
    assert moment_costs.ratio(a, moment_costs.down(h, torch.zeros_like(h))) == 1


def test_coupled_optimizer():
    # A layer may have a joint benefit that neither independent upgrade has.
    rows = [
        {"layer": i, "pairs": {"33": 10.0, "34": 5.0, "43": 6.0, "44": 1.0}}
        for i in range(40)
    ]
    for i in range(6, 40):
        rows[i]["pairs"] = dict.fromkeys(rows[i]["pairs"], 0.0)
    rows[0]["pairs"] = {"33": 23.0, "34": 23.0, "43": 23.0, "44": 0.0}
    layout = budgets.joint(rows, 4, "mixer", 4)
    capacity = layout["capacity"]
    choices = list(itertools.product((3, 4), repeat=2))
    best = math.inf
    for trial in itertools.product(choices, repeat=6):
        cost = sum(2 * a + b - 9 for a, b in trial)
        if cost <= capacity:
            best = min(
                best,
                sum(
                    rows[i]["pairs"][str(a) + str(b)] for i, (a, b) in enumerate(trial)
                ),
            )
    assert layout["proxy_error"] == best
    assert layout["plan"][0] == [4, 4]
    rows[-1]["pairs"]["43"] = math.nan
    with pytest.raises(ValueError):
        budgets.joint(rows, 4, "mixer", 4)


def test_layout_bits_and_budget():
    n, b = budgets.linear_budget("int8")
    assert n == 2106589184 and b == n * 8 + n // 128 * 16
    assert (
        budgets.linear_budget("hybrid")[1]
        == b - 508559360 * 65 // 8 + budgets.linear_budget("head")[1]
    )
    rows = [
        {
            "layer": i,
            "pairs": {
                str(a) + str(b): 2 / a + 1 / b
                for a, b in itertools.product(range(2, 5), repeat=2)
            },
        }
        for i in range(40)
    ]
    for ple, cap, dense in plans.CHANNEL.values():
        data = budgets.joint(rows, ple, dense, cap)
        storage = data["storage"]
        assert cap - 0.05 < storage["model_bpw"] <= cap
        assert storage["expert_bpw"] <= cap


@pytest.mark.parametrize("bits", (2, 3, 4))
def test_channel_fit(gb10, same, bits):
    x = torch.randn(3, 1024, 2048, dtype=torch.bfloat16, device="cuda")
    w = gb10.moments.incoming(torch.zeros(8192, dtype=x.dtype, device=x.device))[:3]
    assert w.eq(1).all()
    uniform = gb10.pack(x, bits, compact=True)
    weighted = gb10.pack(x, bits, compact=True, prior=w)
    for a, b in zip(uniform.buffers(), weighted.buffers(), strict=True):
        same(a, b)
    z = gb10.moments.hidden(x, w)
    assert z.shape == (3, 512) and z.is_contiguous() and z.amin() > 0
    y = torch.randn(3, 2048, 512, dtype=x.dtype, device=x.device)
    q = gb10.pack(y, bits, compact=True, prior=z)
    same(q.reference(), gb10.kernels.unpack(q))
    for bad in (w, z[0], z.half(), torch.zeros_like(z), z.neg(), z * float("nan")):
        with pytest.raises(ValueError):
            gb10.pack(y, bits, compact=True, prior=bad)
