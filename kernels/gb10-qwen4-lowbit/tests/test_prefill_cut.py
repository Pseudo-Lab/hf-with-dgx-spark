"""GB10 prefill output projection, including mixed lengths and signed zeros."""

from importlib import import_module

import pytest
import torch


class Linear:
    def __init__(self):
        self._gb10_prompt_weight = (
            torch.randn(2048, 4096, device="cuda") / 64
        ).bfloat16()

    def __call__(self, x):
        return torch.nn.functional.linear(x, self._gb10_prompt_weight)


@pytest.mark.parametrize(
    "lengths",
    [
        [33, 33, 64, 64],
        [65, 65, 96, 96],
        [97, 97, 128, 128],
        [33, 64, 65, 96, 97, 128],
        [33, 97, 63, 84, 42, 89, 128, 80],
        [33, 96],
        [96] * 16,
        [128] * 16,
        [33, 64, 65, 96, 97, 129, 327, 512],
        [75, 77, 130, 196, 212, 301, 327],
        [512] * 4,
        [129, 192, 255, 256, 257, 384, 511],
    ],
)
def test_packed(gb10, same, lengths):
    api = import_module(gb10.__name__ + ".prefill_cut")
    mod = Linear()
    x = torch.randn(1, sum(lengths), 4096, device="cuda", dtype=torch.bfloat16)
    x[:, ::31, :] = 0.0
    x[:, ::37, :] = -0.0
    x[:, 1::19, 4::13] *= 2.0**15
    x[:, 2::17, 7::53] *= 2.0**-116
    pieces = x.split(lengths, dim=1)
    wide = max(lengths) > 128
    if wide:
        with pytest.raises(ValueError):
            api.packed(x, mod, lengths)
    result = api.packed(x, mod, lengths, wide=wide)
    for s, r in zip(pieces, result, strict=True):
        same(mod(s), r)


def test_reject(gb10):
    api = import_module(gb10.__name__ + ".prefill_cut")
    w = Linear()._gb10_prompt_weight
    x = torch.ones(34, 4096, device=w.device, dtype=w.dtype)
    assert [api.span(n) for n in (33, 64, 65, 96, 97, 128)] == [
        512,
        512,
        832,
        832,
        4096,
        4096,
    ]
    for n in (32, 129, 33.0, True, None):
        with pytest.raises(ValueError):
            api.span(n)
    with pytest.raises(ValueError):
        api.packed(x[None], object(), [34])
    for t, o, width in (
        (x, w, 4096),
        (x, w, 532),
        (x, w, 512.0),
        (x.float(), w, 512),
        (x, w[:256], 512),
        (x[:0], w, 512),
        (x.t(), w, 832),
        (x.view(-1)[1 : 1 + 4096].view(1, 4096), w, 512),
    ):
        with pytest.raises(ValueError):
            api.project(t, o, width)
