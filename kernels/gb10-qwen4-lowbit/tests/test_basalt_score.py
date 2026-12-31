"""Exercise the next-token offset, top-k censor and aggregate tail on CPU."""

import math

import numpy as np
import pytest
import torch

import basalt_score as sc


def test_floor_except_target():
    # Query positions 0 and 2 predict the *following* assistant token.
    # Only the first target belongs to its reference top-K.
    ref = {
        "row_off": np.array([0, 2, 2, 4, 4]),
        "topk_ids": np.array([4, 3, 2, 1]),
        "tokens": np.array([7, 3, 1, 8]),
        "topk_lp": np.log(np.array([0.5, 0.25, 0.5, 0.25])),
        "leftover": np.array([0.25, 0, 0.25, 0]),
    }
    got = sc.grouped(
        ref,
        np.array([0, 2]),
        np.array([0, 0, 1, 1]),
        np.log([0.5, 0.0625, 0.5, 0.125]),
        np.array([4, 1]),
        np.log([0.5, 0.5]),
        np.log([0.25, 0.25]),
    )
    assert got["target_recovered"] == 1 and got["below_floor"] == 2
    assert got["top1"] == 1 and got["top1_with_ties"] == 2
    assert got["nll"] == pytest.approx(math.log(16))
    first = 0.25 * math.log(4) + 0.25 * math.log(0.25 / 0.4375)
    second = 0.25 * math.log(2) + 0.25 * math.log(0.25 / 0.375)
    assert got["kl_sum"] == pytest.approx(first)
    assert got["direct_kl_sum"] == pytest.approx(first + second)


def test_two_segments_boundary_and_tail():
    # Include the 192-row FP32 scratch boundary and an earlier conversation.
    n = 203
    g = torch.Generator().manual_seed(814)
    x = torch.randn(n, 320, generator=g).bfloat16()
    q = x.float().log_softmax(dim=-1)
    key = q.argmax(1).numpy()
    probs = q.max(1).values.numpy()
    ref = {
        "row_off": np.r_[0, 0, 1, np.arange(1, n + 2)],
        "topk_ids": np.r_[1, key],
        "topk_lp": np.r_[-1.0, probs],
        "tokens": np.r_[2, 3, 4, 5, key],
        "leftover": np.r_[0.0, 0.0, 0.0, 1.0 - np.exp(probs.astype(np.float64))],
    }
    entry = ({"answers": n, "entries": n}, 3, np.arange(n) + 3, np.arange(n))
    d = sc.score(x, ref, entry)
    assert abs(d["kl_sum"]) < 1e-5
    assert d["top1"] == n and d["below_floor"] == 0
    assert d["nll"] == pytest.approx(-probs.astype(np.float64).sum())
