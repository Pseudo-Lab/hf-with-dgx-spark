"""Membership is observable only as a causal mask, never as ordered integer IDs."""

import importlib

import pytest
import torch


def module(kernel):
    return importlib.import_module(kernel.__name__ + ".membership")


@pytest.mark.parametrize(
    "n",
    [
        2049,
        2052,
        2177,
        3075,
        3969,
        4096,
        4097,
        8191,
        8192,
        8193,
        16129,
        16384,
        16385,
        32641,
        32768,
    ],
)
@torch.inference_mode()
def test_prefix_cutoff(kernel, gb10, same, n):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        select_compression_indices,
    )

    api = module(kernel)
    w = (n + 3) // 4
    dots = torch.randn((1, n, 4, w), device="cuda")
    # Cases include very close FP32 scores, positive and negative zero,
    # subnormals, NaNs, infinities, repeated digits and an all-tied cutoff.
    dots[:, ::13].zero_()
    dots[:, 1::13].round_()
    dots[:, 2::13, :, ::3] = torch.inf
    dots[:, 3::13, :, ::2] = torch.nan
    dots[:, 4::13].fill_(-0.0)
    dots[:, 5::13, :, ::2] = float("-inf")
    dots[:, 6::13].abs_().mul_(1e-39)
    x = torch.arange(w, device="cuda", dtype=torch.int32)
    dots[:, 7::13] = (x.remainder(3) + 0x3F800000).view(torch.float32)
    dots[:, 8::13].mul_(1e38)
    mask = torch.arange(n + 1, device="cuda")[None, :]
    out = api.prefix(dots, mask)
    assert isinstance(out, api.Membership)
    assert out.bits.nbytes == 4 * n * ((n + 127) // 128)
    assert api.prefix(dots, mask + 1) is None
    assert api.prefix(dots, (mask - 1).clamp_min(0)) is None
    assert api.prefix(dots, mask.int()) is None
    assert api.prefix(dots[:, :, :, :-1], mask) is None
    # Directly compare the documented Transformers operations. Release
    # the large head tensor before building the ordered reference.
    scores = dots.relu().sum(-2) / 128**0.5
    del dots
    ref = select_compression_indices(scores, mask, 2048, group_size=4)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        original = gb10.qsa._selection_mask(ref[:, start:end].contiguous(), n)
        same(out.expand(start, end, n), original)
        length = min(n, end + 128)
        same(out.expand(start, end, length), original[..., :length])
    for args in ((0, n, n + 1), (-1, n, n), (0, n + 1, n), (2, 2, n)):
        with pytest.raises(ValueError):
            out.expand(*args)


@pytest.mark.parametrize("width", [1024, 2048, 4096, 8192])
@torch.inference_mode()
def test_decode_cutoff(kernel, gb10, same, width):
    api = module(kernel)
    fallback = importlib.import_module(kernel.__name__ + ".ranking")
    dots = torch.randn((16, 4, width), device="cuda")
    s = torch.arange(16, device="cuda")
    dots[0].zero_()
    dots[1].round_()
    dots[2, 0, ::2] = torch.nan
    dots[3, :, ::2] = torch.inf
    dots[4].abs_().mul_(1e-40)
    dots[6] = 0
    dots[8:] = dots[:8].flip(0)
    assert api.decode(dots, s.int()) is None
    for pos in (s + 2044, s + width * 4 - 16, s + width * 2):
        assert api.decode(dots[:15], pos[:15]) is None
        for d in (*range(1, 9), 16):
            actual = api.decode(dots[:d], pos[:d])
            expected = fallback.mask(dots[:d], pos[:d])
            same(actual, expected)
