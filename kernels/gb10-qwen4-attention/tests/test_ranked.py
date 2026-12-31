"""Check the fixed GB10 prefix against the original per-position operations."""

import math

import pytest
import torch


def bf(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("cap", [0, 1024, 32769, 65536, True, 4096.0])
def test_unsupported_capacity(kernel, cap):
    with pytest.raises(ValueError):
        kernel.bounded.Prefix("cpu", cap)


@pytest.mark.parametrize("cap", [4096, 8192, 16384, 32768])
@torch.inference_mode()
def test_index_membership(kernel, gb10, same, cap):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        select_compression_indices,
    )

    # Compare the live physical indices, not the sorted rank of tied keys.
    # Also walk both sides of the threshold and incomplete 4-token groups.
    groups = bf(1, cap // 4, 128)
    query = bf(8, 1, 4, 128)
    for tied in (False, True):
        if tied:
            groups.copy_(groups[:, :16].repeat(1, cap // 64, 1))
        for d in (1, 2, 3, 4, 5, 6, 7, 8):
            for start in {2045, cap // 2 - 3, cap - d}:
                pos = torch.arange(start, start + d, device=query.device)
                actual = kernel.causal.selection(query[:d], groups, pos)
                for j in range(d):
                    n = start + j + 1
                    full = (
                        groups[:, : (n + 3) // 4].transpose(-1, -2).float().unsqueeze(1)
                    )
                    score = (query[j : j + 1].float() @ full).relu().sum(
                        -2
                    ) / math.sqrt(128)
                    counts = torch.arange(n + 1, device=query.device)
                    ids = select_compression_indices(score, counts[None], 2048, 4)
                    expected = kernel.qsa._selection_mask(ids, n)
                    same(actual[j, :n], expected.flatten())


@pytest.mark.parametrize("cap", [4096, 32768])
@torch.inference_mode()
def test_topk_cutoff(kernel, gb10, same, cap):
    width = cap // 4
    steps = torch.arange(width, device="cuda")
    f = torch.rand(width, device="cuda")
    close = (
        torch.ones_like(f).view(torch.int32).add_(steps.int() % 3).view(torch.float32)
    )
    scores = torch.stack([f, (steps % 17).float(), f * 0, close, torch.ones_like(f)])
    scores[-1, :513] = torch.inf
    scores[-1, 315] = torch.nan
    dots = scores[:, None, :].expand(-1, 4, -1).contiguous()
    for n in (513, 653, 1023, width - 1, width):
        pos = torch.full((len(scores),), n * 4 - 1, device="cuda")
        actual = kernel.ranking.mask(dots, pos)[:, : 4 * n : 4]
        expected = torch.zeros_like(actual)
        for j, s in enumerate(dots):
            reference = s[:, :n].relu().sum(0) / math.sqrt(128)
            expected[j, reference.topk(512).indices] = True
        same(actual, expected)


@pytest.mark.parametrize("d", (1, 2, 3, 4, 5, 6, 7, 8))
@torch.inference_mode()
def test_long_order_and_causality(kernel, gb10, same, d):
    cap = 32768 if d in (1, 3, 8) else 4096
    buf = kernel.bounded.Prefix("cuda", cap)
    q = bf(d, 1, 16, 256)
    k, v = buf.keys, buf.values
    watch = kernel.watch
    mask = torch.rand((d, cap), device=q.device) < (1600 / cap)
    mask[:, 0] = True
    for start in (cap - d, 2046, 127):
        pos = torch.arange(start, start + d, device=q.device)
        k[:, :, : start + d].normal_()
        v[:, :, : start + d].normal_()
        k[:, :, start + d :] = float("nan")
        v[:, :, start + d :] = float("nan")
        watch.mark(k, v, buf.unsafe, None, cap)
        actual = kernel.causal.attend(q, k, v, pos, mask, unsafe=buf.unsafe)
        same(actual, kernel.causal.attend(q, k, v, pos, mask))
        for i in range(d):
            n = start + i + 1
            gold = torch.nn.functional.scaled_dot_product_attention(
                q[i].reshape(1, 2, 8, 256),
                k[:, :, :n].contiguous(),
                v[:, :, :n].contiguous(),
                mask[i, :n].reshape(1, 1, 1, n),
                scale=0.0625,
            )
            same(actual[i], gold.reshape_as(actual[i]))
        if d > 1:
            # NaNs in later candidate slots must not reach the first query.
            k[:, :, start + 1 : start + d] = torch.nan
            v[:, :, start + 1 : start + d] = torch.nan
            watch.mark(k, v, buf.unsafe, pos, d)
            same(
                actual[0],
                kernel.causal.attend(q, k, v, pos, mask, unsafe=buf.unsafe)[0],
            )


@torch.inference_mode()
def test_sparse_guard(kernel, gb10, same):
    buf = kernel.bounded.Prefix("cuda", 4096)
    k, v = buf.keys, buf.values
    k.normal_()
    v.normal_()
    k[0, 0, 9, 128] = torch.nan
    k[0, 0, 112, 127] = 2.0**33
    v[0, 1, 777, 130] = torch.inf
    v[0, 1, 2013, 129] = -(2.0**80)
    v[0, 1, 2014, 129] = -(2.0**32)
    guard = kernel.watch
    guard.mark(k, v, buf.unsafe, None, 4096)
    gold = ~((k.abs() <= 2.0**32) & (v.abs() <= 2.0**32)).all(-1).all(1).flatten()
    same(buf.unsafe, gold)
    positions = torch.arange(4080, 4088, device=k.device)
    k[0, 1, 4084, 2] = torch.inf
    guard.mark(k, v, buf.unsafe, positions, 8)
    gold[4084] = True
    same(buf.unsafe, gold)
    q = bf(8, 1, 16, 256)
    q[5, 0, 3, 16] = torch.nan
    needed = torch.zeros(8, 4096, dtype=torch.bool, device=q.device)
    needed[:, 24:224] = True
    needed[1, 240:250] = True
    rows = torch.arange(4096, device=q.device)
    for pair in (True, False):
        allowed = guard.choose(q, buf.unsafe, needed, positions, pair)
        expected = needed | gold
        expected[5, :] = True
        stride = 2 if pair else 1
        union = expected.reshape(-1, stride, 4096).any(1)
        same(allowed, union & (rows[None] <= positions[stride - 1 :: stride, None]))
    # The guarded path must keep the NaN payloads of the full read.
    full = kernel.causal.attend(q, k, v, positions, needed)
    same(full, kernel.causal.attend(q, k, v, positions, needed, unsafe=buf.unsafe))


@pytest.mark.parametrize("cap", [4096, 8192, 16384, 32768])
@torch.inference_mode()
def test_all_index_dots(kernel, gb10, same, cap):
    q = bf(16, 1, 4, 128)
    k = bf(1, cap // 4, 128)
    full = k.transpose(-1, -2).float().unsqueeze(1)
    expected = torch.cat([row[None].float() @ full for row in q]).view(16, 4, -1)
    for d in (*range(1, 9), 16):
        same(kernel.ranking.scores(q[:d], k), expected[:d])


@torch.inference_mode()
def test_top512_cancellation(kernel, gb10, same):
    """The last admitted group must not depend on the number of proposals."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        select_compression_indices,
    )

    q = bf(4, 1, 4, 128).zero_()
    q[:, :, 0, [0, 1, 16]] = 1
    k = bf(1, 8192, 128).zero_()
    k[:, :511, 0] = 1
    k[:, 511, 0] = 2.0**-26
    k[:, 512, [0, 1, 16]] = k.new_tensor([1.0, 2.0**-25, -1.0])
    pos = torch.arange(2051, 2055, device=q.device)
    dots = kernel.ranking.scores(q, k)
    same(dots[:, 0, 512], torch.full((4,), 2.0**-25, device=q.device))
    chosen = kernel.causal.selection(q, k, pos)
    for j in range(4):
        n = 2052 + j
        mat = k[:, : (n + 3) // 4].transpose(-1, -2).float().unsqueeze(1)
        scores = (q[j : j + 1].float() @ mat).relu().sum(-2) / math.sqrt(128)
        counts = torch.arange(n + 1, device=q.device)[None]
        ids = select_compression_indices(scores, counts, 2048, 4)
        same(chosen[j, :n], kernel.qsa._selection_mask(ids, n).flatten())
    assert chosen[:, 2048:2052].all() and not chosen[:, 2044:2048].any()
