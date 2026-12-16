"""Lossless GB10 input projections for two adjacent attention stripes."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

import batch128_check as check
import generate


def test_dispatch(kernel):
    mod = importlib.import_module(kernel.__name__ + ".qkv")
    calls = []
    tiles = NS(
        low=None,
        high=None,
        literals=None,
        vectorized=False,
        binding=(None, {k: k for k in mod.NAMES}, lambda *a: calls.append(a)),
    )
    first = NS(shape=(4, 2048, 2048), tiles=tiles)
    second = NS(shape=(2, 2048, 2048), tiles=tiles)
    x = torch.arange(32 * 2048, dtype=torch.float32).to(torch.bfloat16).view(32, 2048)
    for n in range(17, 33):
        for gate in [None, second]:
            parts = mod._apply(x[:n], first, gate)
            key, blocks, threads, raw, *args = calls[-1]
            assert key == "attn_in_d32" and threads == 256 and len(args) == 7
            rows = (8192, 4096) if gate else (8192,)
            assert blocks * threads == 16 * sum(rows)
            assert [a.shape for a in parts] == [(n, m) for m in rows]
            unpacked = raw.transpose(1, 2).reshape(32, 2048)
            assert torch.equal(x[:n], unpacked[:n]) and not unpacked[n:].count_nonzero()
            if gate:
                assert parts[1].data_ptr() - parts[0].data_ptr() == 32 * 8192 * 2
    with pytest.raises(ValueError):
        mod._apply(x, NS(shape=(1, 2048, 4096), tiles=tiles))
    tiles.vectorized = True
    with pytest.raises(ValueError):
        mod._apply(x, first)


@pytest.mark.parametrize("indexed", [False, True])
def test_all_join_boundaries(kernel, monkeypatch, indexed):
    m = importlib.import_module(kernel.__name__ + ".batch")
    owner = NS()
    layer = NS(
        self_attn=owner if indexed else None, linear_attn=None if indexed else owner
    )

    def before(parts, i, layer, values):
        return values, values, values

    def project(op, inputs, flag):
        assert op is owner and flag == indexed
        calls.append(sum(len(t) for t in inputs))
        return tuple((t + 1,) if indexed else (t + 1, t + 2) for t in inputs)

    def after(parts, i, layer, values, ys, fs, angles, projected=None):
        if projected is not None:
            assert len(ys) == len(projected)
            for t, z in zip(ys, projected, strict=True):
                assert torch.equal(z[0], t + 1)
                if not indexed:
                    assert torch.equal(z[1], t + 2)
        for p, v, a in zip(parts, values, angles, strict=True):
            assert torch.equal(p, v) and torch.equal(a, v)
        return values

    monkeypatch.setattr(m, "_attn_inputs", before)
    monkeypatch.setattr(m, "panel_parts", project)
    monkeypatch.setattr(m, "_attn_outputs", after)
    for width in range(17, 129):
        calls = []
        groups, spans = m._layout(width)
        x = torch.arange(width)
        parts = [x[span] for span in groups]
        group = NS(
            parts=parts,
            stripes=spans,
            attn_tile=32,
            runner=NS(prefixes={3: object()} if indexed else {}),
        )
        assert torch.equal(torch.cat(list(m._steps(group, 3, layer, parts, parts))), x)
        assert len(calls) == len(spans) // 2 and all(17 <= n <= 32 for n in calls)


@pytest.mark.parametrize("indexed", [False, True])
def test_panel_bits(gb10, same, indexed):
    mod = importlib.import_module(gb10.__name__ + ".qkv")
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True)
    raw = torch.randn(mod.QKV.shape, device=device, dtype=torch.bfloat16) / 64
    raw[:, 0, ::3].zero_()
    raw[-1, 4, 3::128] *= 2**17
    g = torch.randn(mod.EXTRA["in_proj_z"], device=device, dtype=raw.dtype) / 64
    first = mod.Projection(raw, binding) if indexed else mod.QKV(raw, binding)
    second = None if indexed else mod.Projection(g, binding)
    x = torch.randn(32 * 2048 + 1, device=device, dtype=raw.dtype)[1:].view(32, 1, 2048)
    wanted = [
        torch.cat(
            [torch.nn.functional.linear(row, mat.view(-1, 2048)) for row in x.split(1)]
        )
        for mat in ([raw] if indexed else [raw, g])
    ]
    for n in range(17, 33):
        for a, b in zip(mod.panel(x[:n], first, second), wanted, strict=True):
            same(a, b[:n])
    for bad in (
        x[:16],
        x.repeat(2, 1, 1),
        x.float(),
        x.cpu(),
        x.expand(-1, 2, -1),
        x[:, :, :1024],
    ):
        with pytest.raises(ValueError):
            mod.panel(bad, first, second)
    if not indexed:
        with pytest.raises(ValueError):
            mod.panel(x, second)


def test_guards_and_replay_log(kernel):
    m = importlib.import_module(kernel.__name__ + ".batch")
    cfg = {
        "batch_size": 128,
        "attn_tile": 32,
        "engine": "stream",
        "capacity": 2048,
        "mtp": None,
        "dflash": None,
        "rust_experts": True,
        "rust_attn_proj": True,
    }
    generate.grouped_conditions(NS(**cfg))
    for opts in [
        {"batch_size": 16},
        {"rust_vector_attn": True},
        {"rust_attn_proj": False},
        {"attn_tile": 32.0},
        {"attn_tile": True},
        {"attn_tile": 8},
    ]:
        with pytest.raises(ValueError, match="attn-tile"):
            generate.grouped_conditions(NS(**{**cfg, **opts}))
    for bad in (True, 32.0, 0, 8, 24, 32):
        with pytest.raises(ValueError, match="attn-tile"):
            m.Batch(None, 16, attn_tile=bad)
    for i, tile in enumerate((16, 32, 32, 16)):
        calls = (
            [
                name
                for j in range(40)
                for name in ["panel_query" if j % 4 == 3 else "panel_joint"] * 4
            ]
            if tile == 32
            else []
        )
        row = {"attn_tile": tile, "panels": calls, "wide_projected": 8064, "panel": 32}
        check.check_attention(row, i, screen=False)
        check.check_screen(row, 128, False, i, attn=True)
        for opts in [
            {"attn_tile": 32.0},
            {"panels": calls + ["panel_query"]},
            {"panels": calls[::-1] if calls else None},
        ]:
            with pytest.raises(ValueError):
                check.check_attention({**row, **opts}, i, screen=False)
        with pytest.raises(ValueError):
            check.check_screen(
                {**row, "wide_projected": 8063}, 128, False, i, attn=True
            )
