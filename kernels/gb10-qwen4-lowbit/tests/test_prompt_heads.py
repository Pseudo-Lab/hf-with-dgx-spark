"""Bitwise joint GEMMs and one calibration-free dispatch check per length."""

from collections import Counter
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from kernels import get_local_kernel


@pytest.fixture
def heads(gb10):
    dev = torch.device("cuda", torch.cuda.current_device())
    att = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    binding = gb10.front.qualify(dev)
    assert binding is not None
    return import_module(gb10.__name__ + ".prompt_heads"), SimpleNamespace(
        device=dev, front=binding, tables=att.tables.lookup(dev)
    )


def _case(dev, n):
    def noise(*s):
        return torch.randn(*s, device=dev, dtype=torch.bfloat16)

    x = noise(1, n, 8192)
    w = noise(256, 8192) * 0.016
    g = noise(4, 8192) * 0.008
    x[:, 0].zero_()
    x[:, 1].fill_(-0.0)
    x[:, 2].mul_(2.0**-127)
    x[:, 3].mul_(2.0**96)
    x[:, 4::11, ::2].mul_(64)
    w[0].zero_()
    w[1, ::16].mul_(1024)
    # Straddle both 64-wide slice boundaries.
    for j, b in enumerate((2752, 5504)):
        x[:, 5 + j].zero_()
        x[:, 5 + j, b - 1 : b + 1].fill_(1)
    return x, w, g


@pytest.mark.parametrize(
    "n",
    [
        6145,
        6175,
        6176,
        7168,
        7680,
        8154,
        8192,
        8195,
        8241,
        12288,
        16384,
        16676,
        17475,
        20480,
        24576,
        30713,
        32257,
        32768,
    ],
)
def test_blas_splits(heads, n, same):
    mod, r = heads
    x, w, g = _case(r.device, n)
    a, b = mod._run(r.front, x, w, g, r.tables[0])
    same(a, F.silu(F.linear(x, w) / 4))
    same(b, F.linear(x, g))


def test_two_tiles(heads, same):
    # Exercise a full and an incomplete tile under racecheck. The launch
    # itself is length independent. Compute the reference at the full
    # length to retain precisely the qualifying GEMMs.
    _, r = heads
    x, w, g = _case(r.device, 6145)
    a, b = F.silu(F.linear(x, w) / 4), F.linear(x, g)
    n = 33
    short = x[:, :n].clone()
    y, z = a[:, :n].new_empty((1, n, 256)), b[:, :n].new_empty((1, n, 4))
    _, fn, launch = r.front
    launch(
        fn["prompt_heads"], 2, 128, short, w, g, r.tables[0], y, z, rows=2, control=n
    )
    same(a[:, :n], y)
    same(b[:, :n], z)


def test_invalid_shapes(heads):
    mod, r = heads
    x, w, g = _case(r.device, 6145)
    t = r.tables[0]
    bad = w.new_empty(w.numel() + 1)[1:].view_as(w)
    for args in [
        (x[:, :6144], w, g, t),
        (x, w, bad[:4], t),
        (x, bad, g, t),
        (x, w, g.T, t),
        (x, w, g, t[:-1]),
        (x.float(), w, g, t),
        (x, w, g.float(), t),
    ]:
        with pytest.raises(ValueError):
            mod._run(r.front, *args)


@pytest.mark.parametrize("failure", [False, True])
def test_verdict_per_length(heads, same, monkeypatch, failure):
    mod, r = heads
    x, w, g = _case(r.device, 6150)
    down = mod.dense.PackedLinear(mod.dense.lossless.encode(w[None]))
    layer = torch.nn.Linear(8192, 4, bias=False, device=r.device, dtype=w.dtype).eval()
    layer.weight.copy_(g)
    op = SimpleNamespace(input_mix_weight_down=down, block_inject_weight=layer)
    counts, cache = Counter(), {}
    run = mod._run
    probes = []

    def fault(*args):
        probes.append(args[1].size(1))
        y, z = run(*args)
        z.view(torch.int16)[0, -1, -1].bitwise_xor_(1)
        return y, z

    if failure:
        monkeypatch.setattr(mod, "_run", fault)
    before = torch.cuda.get_rng_state()
    for n in (6150, 6146):
        data = x[:, :n]
        want = F.silu(down(data) / 4), layer(data)
        for i in range(2):
            with monkeypatch.context() as m:
                if i == 1:

                    def unexpected(*_args, **_kw):
                        pytest.fail("recomputed a reference after qualification")

                    m.setattr(F, "linear", unexpected)
                result = mod.project(r, op, data, cache, counts)
            if failure:
                assert result is None
            else:
                same(result[0], want[0])
                same(result[1], want[1])
        down._gb10_prompt_weight = w
    assert probes == ([6150, 6146] if failure else [])
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert counts == {
        "heads_probes": 2,
        ("heads_fallback" if failure else "prompt_heads"): 4,
    }
    assert cache == {6150: not failure, 6146: not failure}
    # Revoke the verified dispatch after the successful verdict.
    settings = torch.backends.cuda.matmul
    try:
        settings.allow_bf16_reduced_precision_reduction = (False, False)
        assert mod.project(r, op, x, cache, counts) is None
    finally:
        settings.allow_bf16_reduced_precision_reduction = (True, True)
    with layer.register_forward_hook(lambda *_: None):
        assert mod.project(r, op, x, cache, counts) is None
    assert mod.project(r, op, x[:, :6144], cache, counts) is None
    op.block_inject_weight = None
    assert mod.project(r, op, x, cache, counts) is None
    assert counts["heads_probes"] == 2
