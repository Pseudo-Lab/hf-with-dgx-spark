"""Bit comparisons around residual mixer tile and prompt boundaries."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel


@pytest.fixture
def mix(gb10):
    device = torch.device("cuda", torch.cuda.current_device())
    att = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    tables = att.tables.lookup(device)
    binding = gb10.front.qualify(device)
    assert binding is not None
    return import_module(gb10.__name__ + ".prompt_mix"), device, binding, att, tables


def _case(mix, same, n, inject):
    mod, dev, binding, att, tables = mix

    def value(*shape):
        return torch.randn(shape, device=dev, dtype=torch.bfloat16)

    w = value(8192, 256) * 0.053
    inner = value(1, n, 256)
    s = value(1, n, 8192)
    s[:, 0].fill_(-0.0)
    s[:, 1].mul_(2.0**-126)
    s[:, 2].mul_(2.0**-132)
    s[:, 3].mul_(2.0**90)
    s[:, 4, 2048:4096].copy_(-s[:, 4, :2048])
    s[:, 4, 6144:].copy_(-s[:, 4, 4096:6144])
    inner[:, 4].zero_()
    inner[:, 5].mul_(2.0**-125)
    inner[:, 6].mul_(2.0**80)
    inner[:, 7].fill_(-0.0)
    inner[:, -1].fill_(1.0)
    f = value(1, n, 4) if inject else None
    if inject:
        count = min(65536, n * 4)
        f.view(torch.int16).flatten()[:count].copy_(
            torch.arange(count, device=dev, dtype=torch.int32).short()
        )
    gate = torch.nn.functional.linear(inner, w)
    expected, expected_f = att.gates._combine(s, gate, f, tables)
    del gate
    out, actual_f = mod._run(binding, inner, w, s, f, tables)
    same(out, expected)
    if inject:
        same(actual_f, expected_f)
    else:
        assert actual_f is expected_f is None


@pytest.mark.parametrize("n", [256, 257, 514, 2048, 2049, 2177, 17475, 32768])
@pytest.mark.parametrize("inject", [False, True])
def test_mixer_tiles(mix, same, n, inject):
    _case(mix, same, n, inject)


def test_mixer_qualification(mix):
    from cuda.bindings import driver as cu

    mod, dev, _, att, _ = mix
    status, ctx = cu.cuCtxGetCurrent()
    assert status == cu.CUresult.CUDA_SUCCESS
    before = torch.cuda.get_rng_state()
    assert mod._probe(int(ctx), dev.index, att)
    assert torch.equal(before, torch.cuda.get_rng_state())


def test_mixer_guard(mix):
    mod, dev, binding, _, tables = mix

    def allocate(*s):
        return torch.empty(s, dtype=torch.bfloat16, device=dev)

    x = allocate(1, 256, 256)
    w = allocate(8192, 256)
    s = allocate(1, 256, 8192)
    f = allocate(1, 256, 4)
    misaligned = allocate(w.numel() + 1)[1:].view_as(w)
    for candidate in [
        (x[:, :255], w, s, f),
        (x, misaligned, s, f),
        (x, w.T, s, f),
        (x, w, s[:, :, :4096], f),
        (x, w, s, f.float()),
        (x, w, s, f[:, :, :3]),
    ]:
        with pytest.raises(ValueError):
            mod._run(binding, *candidate, tables)
    with pytest.raises(ValueError):
        mod._run(binding, x, w, s, f, (tables[0], tables[1][:-1], tables[2]))
