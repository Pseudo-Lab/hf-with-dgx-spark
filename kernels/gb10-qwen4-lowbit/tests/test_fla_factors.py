"""Resolve each intermediate cast and reject inconsistent factor counts."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fla_factors_check as check
import fla_witness as witness


def test_cast_positions():
    x = torch.ones(1, 128)
    x[:, 64:] = 2
    inv = torch.rsqrt(x.square().mean(-1) + 1.0e-6)
    for w, g, expected in witness.CASES:
        factor = torch.full_like(x, g).sigmoid()
        values = list(
            check.factorial(x, inv, inv, torch.full_like(x, w), factor, factor)
        )
        order = [3, 1, 2, 0]
        for base in (0, 4, 8, 12):
            assert (
                tuple(int(values[base + i].view(torch.int16)[0, 0]) for i in order)
                == expected
            )


@pytest.mark.parametrize("at,count", [(0, 129), (1, 2), (4, 1), (33, 1), (10, 2)])
def test_bad_factor(at, count):
    record = [1, 0, 0] + [1, 0, 1, 0, 1, 0, 0, 1] * 4
    check.validate_row(record, 128)
    record[at] = count
    with pytest.raises(ValueError):
        check.validate_row(record, 128)
