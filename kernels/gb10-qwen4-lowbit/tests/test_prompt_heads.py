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
    expected = F.silu(F.linear(x, w) / 4), F.linear(x, g)
    for mode in (None, "rows64", "panels64"):
        matrix = mod._pack(w) if mode == "panels64" else w
        a, b = mod._run(r.front, x, matrix, g, r.tables[0], mode)
        same(a, expected[0])
        same(b, expected[1])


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


@pytest.mark.parametrize("mode", ["rows64", "panels64"])
def test_wide_tiles(heads, same, mode):
    """Tile and slice tails, including rows immediately after a block boundary."""
    mod, r = heads
    x, w, g = _case(r.device, 6145)
    a, b = F.silu(F.linear(x, w) / 4), F.linear(x, g)
    n = 65
    short = x[:, :n].clone()
    y, z = a[:, :n].new_empty((1, n, 256)), b[:, :n].new_empty((1, n, 4))
    y.fill_(float("nan"))
    z.fill_(float("nan"))
    _, fn, launch = r.front
    tiles = mod._pack(w) if mode == "panels64" else w
    launch(
        fn["prompt_heads_" + mode],
        2,
        256,
        short,
        tiles,
        g,
        r.tables[0],
        y,
        z,
        rows=2,
        control=n,
    )
    same(a[:, :n], y)
    same(b[:, :n], z)
    bad = w if mode == "panels64" else mod._pack(w)
    with pytest.raises(ValueError):
        mod._run(r.front, x, bad, g, r.tables[0], mode)


@pytest.mark.parametrize("mode", ["rows64", "panels64"])
@pytest.mark.parametrize("failure", [True, False])
def test_head_plan(heads, same, monkeypatch, mode, failure):
    mod, r = heads
    x, w, g = _case(r.device, 6145)
    with torch.inference_mode(False), torch.no_grad():
        matrix = w.clone()
    down = mod.dense.PackedLinear(mod.dense.lossless.encode(w[None]))
    gate = torch.nn.Linear(8192, 4, bias=False, device=r.device, dtype=w.dtype).eval()
    gate.weight.copy_(g)
    op = SimpleNamespace(input_mix_weight_down=down, block_inject_weight=gate)
    down._gb10_prompt_weight = matrix
    plan = mod.HeadPlan(mode)
    hits = Counter()
    expected = F.silu(F.linear(x, w) / 4), F.linear(x, g)
    baseline = mod._run

    def fault(*args):
        y, z = baseline(*args)
        z.view(torch.int16)[0, -1, -1].bitwise_xor_(1)
        return y, z

    def unexpected(*_a, **_kw):
        pytest.fail("called the original GEMM after qualification")

    if failure:
        monkeypatch.setattr(mod, "_run", fault)
    for trial in range(3):
        if trial == 2:
            matrix.zero_()
            expected = (torch.zeros_like(expected[0]), expected[1])
        if trial == 1:
            monkeypatch.setattr(F, "linear", unexpected)
        out = mod.project(r, op, x, plan, hits)
        if failure:
            assert out is None
        else:
            for a, b in zip(out, expected, strict=True):
                same(a, b)
    assert plan == {6145: not failure}
    assert hits["heads_probes"] == 1
    assert hits["heads_panel_copies"] == (
        2 if mode == "panels64" and not failure else 0
    )
    assert hits["heads_fallback" if failure else "prompt_heads_" + mode] == 3


def test_private_panels(heads, same):
    mod, r = heads
    with torch.inference_mode():
        _, w, _ = _case(r.device, 6145)
        assert w.is_inference()
        owner = torch.nn.Module()
        owner._gb10_prompt_weight = w
        plan = mod.HeadPlan("panels64")
        seen = Counter()
        for _ in range(2):
            tiled = plan.packed(owner, w, seen)
            same(tiled.transpose(0, 1).contiguous().view_as(w), w)
            w.neg_()
        assert not plan.panels and seen["heads_panel_copies"] == 2
    for mode in (None, False, 64, "blocks"):
        with pytest.raises(ValueError):
            mod.HeadPlan(mode)
