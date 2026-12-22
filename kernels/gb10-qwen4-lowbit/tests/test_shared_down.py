"""Regression tests for fused BF16 products and private shared expert rows."""

import importlib
import itertools
from types import SimpleNamespace as Box

import pytest
import torch
import torch.nn.functional as F

import gate_round_check as oracle


def micro(n, m, k, cols):
    x = torch.zeros(n, k, device="cuda", dtype=torch.bfloat16)
    x[:, cols] = x.new_tensor([2**-133, -(2**-133), 2**-132, -(2**-132)] * 4)[:n, None]
    w = x.new_zeros(m, k)
    w[:, cols] = x.new_tensor(
        list(itertools.permutations([2**-16, 2**-17, 0.5, -(2**-16)]))
    ).repeat((m + 23) // 24, 1)[:m]
    return x, w


def linear(x, w):
    return torch.cat([F.linear(row, w) for row in x.split(1)])


def integer_word(n, m):
    return (
        torch.tensor(oracle.values(True), device="cuda", dtype=torch.int16)
        .repeat(4, (m + 23) // 24)[:n, :m]
        .contiguous()
        .view(torch.bfloat16)
    )


def load(api, name):
    return importlib.import_module(api.__name__ + "." + name)


@pytest.mark.parametrize("n", range(1, 17))
def test_shared_down_width(gb10, same, n):
    mod = load(gb10, "shared_down")
    binding = load(gb10, "gate_kv").qualify(torch.device("cuda:0"))
    x, w = micro(n, 2048, 512, [0, 1, 2, 3])
    ref = linear(x, w)
    same(ref, integer_word(n, len(w)))
    same(mod.project(binding, x, w), ref)
    if n in (1, 2, 4, 8, 16):
        same(load(gb10, "moe").down(x, w), ref)
    x.normal_()
    w.normal_()
    x[0].fill_(1)
    # Distinguish serial lane order and every distance of the final tree.
    for i, cols in enumerate(
        (
            (0, 1, 2),
            (0, 15, 256),
            (0, 256, 16),
            (0, 16, 32),
            (0, 256, 128),
            (0, 128, 64),
            (0, 64, 32),
            (0, 32, 16),
        )
    ):
        for j in range(3):
            terms = [1.0, -1.0]
            terms.insert(j, 2**-40)
            w[3 * i + j].zero_()
            w[3 * i + j, list(cols)] = x.new_tensor(terms)
    w[32].fill_(-0.0)
    if n > 1:
        x[1].fill_(-0.0)
    if n > 2:
        x[2] *= 2**-125
    a, b = x.clone(), w.clone()
    output = mod.project(binding, x, w)
    same(x, a)
    same(w, b)
    same(output, linear(x, w))
    assert output.shape == (n, 2048) and output.data_ptr() not in (
        x.data_ptr(),
        w.data_ptr(),
    )


@pytest.mark.parametrize("n", (1, 4, 8, 16))
def test_projection_underflow(gb10, same, n):
    x, w = micro(n, 8192, 2048, [0, 16, 32, 48])
    y = w[:2048].clone()
    same(
        load(gb10, "lexical").projections(x, w, y).view(n, -1),
        torch.cat([integer_word(n, m) for m in (8192, 2048)], 1),
    )
    x, w = micro(n, 32, 2048, [0, 32, 64, 96])
    op = Box(in_proj_a=Box(weight=w), in_proj_b=Box(weight=w.clone()))
    same(
        load(gb10, "small").coefficients(op, x),
        integer_word(n, 32)[:, None, :].repeat(1, 2, 1),
    )
    x, w = micro(n, 1664, 2048, [0, 32, 64, 96])
    att = Box(
        k_proj=Box(weight=w[:512]),
        v_proj=Box(weight=w[512:1024]),
        indexer=Box(index_qk_proj=Box(weight=w[1024:])),
    )
    for ranked in (False, True):
        out = load(gb10, "moe").projections(att, x, ranked)
        ref = torch.cat(
            [
                linear(x, p)
                for p in (w[:512], w[512:1024], w[1024 if ranked else 1536 :])
            ],
            1,
        )
        same(torch.cat(out, 1), ref)


def test_shared_down_invalid(gb10):
    mod = load(gb10, "shared_down")
    x = torch.ones(16, 512, dtype=torch.bfloat16, device="cuda")
    w = x.new_ones(2048, 512)
    for a, b in (
        (x[:0], w),
        (x.new_ones(17, 512), w),
        (x[:, :511], w),
        (x.float(), w),
        (x, w.float()),
        (x.cpu(), w.cpu()),
        (x, w[:2047]),
        (x, x.new_empty(512, 2048).t()),
        (x.new_empty(x.numel() + 1)[1:].view_as(x), w),
        (x, w.new_empty(w.numel() + 1)[1:].view_as(w)),
        (torch._neg_view(x), w),
        (x, torch._neg_view(w)),
    ):
        with pytest.raises(ValueError, match="aligned GB10"):
            mod.project(None, a, b)
