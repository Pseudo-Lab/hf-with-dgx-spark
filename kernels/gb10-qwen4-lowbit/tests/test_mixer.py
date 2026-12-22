"""Compare every rounded mixer partial and every batch split."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

import generate


def partials(hyper, x, w):
    n, _, k = x.shape
    _, m, k = w.shape
    y = x.new_empty((n, 43 if k == 8192 else 1, m))
    hyper._hcproj[(m // 16, 43 if k == 8192 else 1)](
        x.view(torch.int32),
        w.low.view(torch.int32),
        None if w.bits == 8 else w.high,
        w.scale if w.bits == 8 else w.tags,
        None if w.bits == 8 else w.literals.view(torch.int32),
        None,
        y,
        m,
        k,
        w.bits,
        1,
        n,
        num_warps=1,
        num_stages=1,
    )
    return y


@pytest.mark.parametrize("down", [True, False])
@pytest.mark.parametrize("signed", [False, True])
def test_projection(gb10, same, down, signed):
    c = importlib.import_module(gb10.__name__ + ".mixer")
    frag = importlib.import_module(gb10.__name__ + ".loss_frag")
    shape = c._DOWN if down else c._UP
    device = torch.device("cuda:0")
    binding = c.front.qualify(device)
    raw = torch.randn(shape, dtype=torch.bfloat16, device=device) / 64
    raw[:, 0].fill_(-0.0)
    raw[:, 2, 31::128] *= 2**18
    raw[:, -1] = 0.0625
    if signed:
        w = c.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        # Include every signed code and the entire positive finite FP16 scale range.
        w.low.view(-1)[:256].copy_(
            torch.arange(-128, 128, dtype=torch.int8, device=device)
        )
        w.scale.view(torch.int16).random_(1, 0x7C00)
        w.scale[:, 0].fill_(2.0**-24)
        w.scale[:, -1].fill_(65504.0)
        c.symmetric.transform(w, fragments=True)
    else:
        w = c.lossless.encode(raw)
        frag.transform(w)
    assert c._layout(w, shape, device) and c._tags(w).item()
    x = torch.randn(128, 1, shape[-1], device=device, dtype=raw.dtype)
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2, :, ::4] = 2.0**-127
    x[3, :, ::2] = -x[3, :, 1::2]
    x[4, :, :-128] = 0
    ref = torch.cat([partials(c.hyper, part, w) for part in x.split(16)])
    for n in (*range(1, 17), 17, 18, 31, 32, 33, 47, 63, 64, 65, 95, 96, 111, 127, 128):
        same(c._project(binding, x[:n], w), ref[:n])
    unaligned = x.new_empty(x.numel() + 1)[1:].view_as(x)
    for bad in (
        x[:0],
        x.float(),
        x[:, :, :128],
        unaligned,
        x._neg_view(),
        x.repeat(2, 1, 1),
        x.squeeze(1),
    ):
        with pytest.raises(ValueError):
            c._project(binding, bad, w)


def test_fragments(kernel):
    c = importlib.import_module(kernel.__name__ + ".mixer")
    cpu = torch.device("cpu")
    w = c.lossless.Verbatim(c._UP, cpu)
    w.literals = torch.empty(128, dtype=torch.uint8)
    w.tags.zero_()
    w.tags[-1] = -1
    assert not c._layout(w, c._UP, cpu)
    w.fragment_words = True
    assert c._layout(w, c._UP, cpu) and c._tags(w)
    for tag in (-2, -(2**31), 128):
        w.tags[-1] = tag
        assert not c._tags(w)
    w.tags[-1] = 0
    assert not c._layout(w, c._DOWN, cpu)
    for name in ("low", "high", "tags", "literals"):
        t = getattr(w, name)
        for bad in (t[1:], t.float(), t.unsqueeze(0)):
            setattr(w, name, bad)
            assert not c._layout(w, c._UP, cpu)
        setattr(w, name, t)
    w.literals = torch.empty(129, dtype=torch.uint8)[1:]
    assert not c._layout(w, c._UP, cpu)
    w.literals = torch.empty(0, dtype=torch.uint8)
    assert c._layout(w, c._UP, cpu) and c._tags(w)


@pytest.mark.parametrize("side", ["_DOWN", "_UP"])
def test_signed_layout(kernel, side):
    mix = importlib.import_module(kernel.__name__ + ".mixer")
    shape = getattr(mix, side)
    cpu = torch.device("cpu")
    w = mix.symmetric.Symmetric(shape, cpu)
    w.low.zero_()
    w.scale.fill_(1)
    assert not mix._layout(w, shape, cpu)
    mix.symmetric.transform(w, fragments=True)
    assert mix._layout(w, shape, cpu) and mix._tags(w)
    for v in (0, -0.0, float("inf"), float("nan"), -1.0):
        w.scale.view(-1)[-1] = v
        assert not mix._tags(w)
    w.scale.fill_(1)
    for name in ("scale", "low"):
        buf = getattr(w, name)
        for bad in (
            buf._neg_view(),
            buf.to(torch.float32),
            buf.view(-1),
            buf.new_empty(buf.numel() + 1)[1:].view_as(buf),
        ):
            setattr(w, name, bad)
            assert not mix._layout(w, shape, cpu)
        setattr(w, name, buf)
    w.train()
    assert not mix._layout(w, shape, cpu)


def test_arguments(kernel):
    m = importlib.import_module(kernel.__name__ + ".batch")
    cfg = {
        "batch_size": 128,
        "engine": "stream",
        "capacity": 2048,
        "mtp": None,
        "dflash": None,
        "rust_experts": True,
        "rust_mixer": True,
    }
    generate.grouped_conditions(NS(**cfg))
    for flags in (
        {"rust_w3": True},
        {"profile": "microscale"},
        {"cached": "w.safetensors"},
    ):
        for n in (17, 50, 128):
            generate.grouped_conditions(
                NS(
                    **{
                        **cfg,
                        **flags,
                        "batch_size": n,
                        "rust_experts": False,
                        "attn_tile": 32,
                    }
                )
            )
    for opts in (
        {"batch_size": 16},
        {"rust_mixer": 1},
        {"rust_mixer": "True"},
        {"rust_experts": False},
    ):
        with pytest.raises(ValueError, match="rust-mixer"):
            generate.grouped_conditions(NS(**{**cfg, **opts}))
    for flag in (True, 1, "True", None):
        with pytest.raises(ValueError, match="rust_mixer"):
            m.Batch(None, 16, rust_mixer=flag)


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("tile", [16, 32])
@pytest.mark.parametrize("packed", [False, True])
def test_mixer_splits(kernel, monkeypatch, indexed, tile, packed):
    b = importlib.import_module(kernel.__name__ + ".batch")
    layer = NS(
        self_attn=object(),
        linear_attn=object(),
        attn_hyper_connection="pre",
        mlp_hyper_connection="post",
        ple=object(),
    )
    runner = NS(
        prefixes={1: object()} if indexed else {},
        front=object(),
        tables=object(),
        attention=object(),
    )

    def residual(att, op, x, tables, *, mixer_binding):
        assert (
            mixer_binding is runner.front
            and att is runner.attention
            and tables is runner.tables
        )
        assert torch.equal(x, batch + (1 if op == "pre" else 5))
        seen.append(op)
        return x + 2, torch.ones_like(x)

    def project(op, parts, flag):
        assert indexed == flag and op is (
            layer.self_attn if indexed else layer.linear_attn
        )
        assert 17 <= sum(map(len, parts)) <= 32
        calls.append(len(parts))
        return [(x + 7,) for x in parts]

    def apply(parts, i, op, ys, angles, projected, *, panel=False):
        assert panel == (packed and projected is not None)
        for j, (p, y) in enumerate(zip(parts, ys, strict=True)):
            assert torch.equal(y, p.tokens + 3)
            if indexed:
                assert torch.equal(angles[j], p.tokens)
            if projected is not None:
                assert torch.equal(projected[j][0], y + 7)
        return [t + 1 for t in ys]

    def linear(parts, i, op, ys, projected, *, panel=False):
        return apply(parts, i, op, ys, None, projected, panel=panel)

    def signed(binding, op, ys, index):
        assert packed and binding is runner.front
        return project(op, ys, index)

    monkeypatch.setattr(b.int8_panel, "inputs", signed)

    monkeypatch.setattr(b.lexical, "independent", lambda s, ple, v, t: v + 1)
    monkeypatch.setattr(b.target, "_residual", residual)
    monkeypatch.setattr(b.small, "join", lambda x, z, f: z + f)
    monkeypatch.setattr(b, "panel_parts", project)
    monkeypatch.setattr(b, "_linear_many", linear)
    monkeypatch.setattr(b, "_indexed_many", apply)
    for width in range(17, 129):
        seen, calls = [], []
        batch = torch.arange(width)
        spans, stripes = b._layout(width)
        values = [batch[s] for s in spans]
        parts = [NS(slots=(), tokens=x) for x in values]
        group = NS(
            runner=runner,
            parts=parts,
            stripes=stripes,
            attn_tile=tile,
            int8_tile=packed and tile == 32,
        )
        xs, ys, fs = zip(*b._mixed_steps(group, 1, layer, values, values), strict=True)
        assert torch.equal(torch.cat(xs), batch + 5)
        assert torch.equal(torch.cat(ys), batch + 7)
        assert torch.equal(torch.cat(fs), torch.ones_like(batch))
        assert seen == ["pre", "post"]
        assert len(calls) == (len(stripes) // 2 if tile == 32 else 0)


def test_captures():
    import batch128_check as check

    for i, active in enumerate((False, True, True, False)):
        row = {
            "rust_mixer": active,
            "mixer_calls": ["mixer_down128", "mixer_up64"] * 81 if active else [],
        }
        check.check_mixer(row, i, attn=True)
        for bad in (
            {"rust_mixer": int(active)},
            {"mixer_calls": ["mixer_up64"]},
            {"mixer_calls": row["mixer_calls"] + ["mixer_down128"]},
        ):
            with pytest.raises(ValueError, match="Mixer"):
                check.check_mixer({**row, **bad}, i, attn=True)
        with pytest.raises(ValueError, match="Mixer"):
            check.check_mixer(row, i, attn=False)


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("which", ["up", "down"])
@pytest.mark.parametrize("tag,pointers", [("", 6), ("i8_", 4)])
def test_short_mixer_control(n, which, tag, pointers):
    import check_ptx

    name = f"mixer_{tag}{which}{n}"
    args = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(pointers)]
    args.append(f".param .u64 {name}_param_{pointers}")
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    text = header + f".visible .entry {name}({', '.join(args)}) {{ret;}}\n"
    assert check_ptx.signatures(text) == {name: pointers + 1}
    with pytest.raises(ValueError, match="active row"):
        check_ptx.signatures(
            text.replace(args[-1], f".param .u64 .ptr .align 1 {name}_param_{pointers}")
        )


@pytest.mark.parametrize(
    "engine,count", [("classic", 1), ("stream", 2), ("stream", 128)]
)
def test_short_mixer_requires_single_stream(kernel, engine, count):
    with pytest.raises(ValueError, match="short mixer"):
        generate.options(
            kernel,
            NS(_gb10_dense="extended"),
            NS(engine=engine, batch_size=count, rust_short_mixer=True),
        )
