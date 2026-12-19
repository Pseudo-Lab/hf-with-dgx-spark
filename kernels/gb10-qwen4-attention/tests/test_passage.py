"""Final-block rounding and fallback tests for long QSA prefill."""

import importlib

import pytest
import torch


def code(kernel):
    return importlib.import_module(kernel.__name__ + ".passage")


def test_exact_coverage(kernel):
    tile = code(kernel)._tiles
    for size in (256, 512, 1024, 2048):
        for n in (2049, 2113, 2175, 2176, 2177, 3072, 32767, 32768):
            end = 0
            for i, j, m in tile(n, size):
                assert end == i and i % 128 == 0
                assert i < j <= m <= n
                assert (j - i) == size or j == n
                # The cutoff retains the original final block, or all
                # keys in the new final block are necessarily masked.
                assert m == n or (j % 128 == 0 and m >= j + 128)
                end = j
            assert end == n
    for bad in (0, 257, 8192, 1.0, True):
        with pytest.raises(ValueError):
            list(tile(32768, bad))


def sample(n, d):
    return torch.randn((1, n, d, 256), dtype=torch.bfloat16, device="cuda").transpose(
        1, 2
    )


@pytest.mark.parametrize("n", (2049, 2175, 2176, 2177, 3075, 4096, 8193))
@torch.inference_mode()
def test_prefix_rounding(kernel, gb10, same, n):
    p = code(kernel)
    q, k, v = sample(n, 16), sample(n, 2), sample(n, 2)
    width = (n + 3) // 4
    scores = torch.randn((1, n, width), device=q.device)
    mask = torch.arange(n + 1, device=q.device).view(1, -1)
    h = p.qsa._select(scores, mask)
    q[:, :, 0] = 0
    k[:, 1, ::5, :16] = -0.0
    v[:, 0, ::2, -20:] = -0.0
    h[:, 5].fill_(-1)
    for trial in range(2):
        if trial:
            h = p.qsa._select(scores.zero_(), mask)
        assert p.eligible(q, k, v, h)
        dense = (
            torch.nn.functional.scaled_dot_product_attention(
                q,
                k.repeat_interleave(8, 1),
                v.repeat_interleave(8, 1),
                p.qsa._selection_mask(h, n),
                scale=0.0625,
            )
            .transpose(1, 2)
            .contiguous()
        )
        for c in (512, 1024, 2048):
            same(p.prefill(q, k, v, h, c), dense)


@torch.inference_mode()
def test_prefix_rejections(kernel, gb10):
    p = code(kernel)
    n = 2049
    q, k, v = sample(n, 16), sample(n, 2), sample(n, 2)
    h = torch.full((1, n, 2051), -1, dtype=torch.int32, device=q.device)
    assert p.safe(q, k, v, h)
    assert not p.safe(q, k, v, h.long())
    assert not p.safe(q, k, v, h[:, :, :-1])
    for z in (q, k, v):
        for value in (float("inf"), float("nan"), -(2**33), 2**33):
            z[0, 0, -1, 4] = value
            assert not p.safe(q, k, v, h)
        z[0, 0, -1, 4] = 0.0
    for wrong in (-2, 19, 2**29):
        h[0, 17, -1] = wrong
        assert not p.safe(q, k, v, h)
