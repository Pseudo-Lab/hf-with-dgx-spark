"""Ordered projection and partial-vector checks for CUDA Rust."""

import importlib

import pytest
import torch


def pair_module(kernel):
    return importlib.import_module(kernel.__name__ + ".pairs")


def test_kernel_schedule(kernel):
    pairs = pair_module(kernel)
    assert len(pairs.NAMES) == len(set(pairs.NAMES)) == 32
    for bits in (4, 8, 12):
        for k in (2048, 4096):
            for n in range(18):
                first = 4 if (k == 4096 and bits != 4) else 6
                d = pairs.shape(bits, k, n)
                if not first <= n <= 16:
                    assert d is None
                else:
                    assert n <= d <= 16
                    assert f"project{bits}_k{k}_d{d}" in pairs.NAMES


@pytest.mark.parametrize("bits", [12, 8, 4])
@pytest.mark.parametrize("shape", [(8192, 2048), (2048, 4096), (2 * 2560, 2048)])
def test_pairs(gb10, bits, shape, same):
    pairs = pair_module(gb10)
    m, k = shape
    tiles = 2 if m == 5120 else m // 2048
    data = torch.randn((tiles, m // tiles, k), device="cuda", dtype=torch.bfloat16)
    data[0, 0].zero_()
    data[0, 1, ::128] *= 2**-22
    data[0, 2, -1] = 2**23 if bits == 12 else 12
    if bits == 12:
        w = gb10.lossless.encode(data)
    elif bits == 8:
        w = gb10.dense.symmetric.pack(data)
    else:
        w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    ref = w.reference().view(m, k)
    gb10.lanes.transform(w)
    binding = gb10.front.qualify(data.device)
    assert binding is not None
    x = torch.randn((16, 1, k), device=data.device, dtype=data.dtype)
    x[4] = -0.0
    x[7, :, ::2] *= 2**22
    x[15] = 0
    expected = torch.cat([torch.nn.functional.linear(t, ref) for t in x.split(1)])
    for n in range(1, 17):
        y = pairs.project(binding, x[:n], w)
        same(y, expected[:n])
        if n > 8:
            same(pairs.project(None, x[:n], w), expected[:n])
    for bad in (x[::2], x.float(), x.cpu(), x.view(16, 2, -1), x[:0]):
        with pytest.raises(ValueError):
            pairs._project(binding, bad, w, 16)
