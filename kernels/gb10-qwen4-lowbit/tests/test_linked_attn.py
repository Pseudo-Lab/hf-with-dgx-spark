"""Causality and compatible verification graphs across adjacent 16-row tiles."""

import importlib
from types import SimpleNamespace as NS

import pytest

import dash_check as check
import dash_run
import generate


@pytest.mark.parametrize("tiles", (2, 4, 8))
@pytest.mark.parametrize("i", (1, 3))
def test_projection_order(kernel, monkeypatch, i, tiles):
    m = importlib.import_module(kernel.__name__ + ".target")
    q = importlib.import_module(kernel.__name__ + ".qkv")
    indexed = i == 3
    runner = NS(prefixes={3: object()}, attention=None, tables=None)
    layer = NS(
        ple=None, attn_hyper_connection=None, self_attn=object(), linear_attn=object()
    )
    tokens = list(range(tiles))
    xs = [p * 100 for p in tokens]
    calls = []

    def lexical(runner, layer, x, token, slab, *, early=None):
        assert early is None
        assert slab == token + 7
        calls.append(("ple", token))
        return x + token

    def project(op, ys, query):
        assert query == indexed and op is (
            layer.self_attn if indexed else layer.linear_attn
        )
        calls.append(("panel", len(ys)))
        return [(y * 7,) if indexed else (y * 7, y + 7) for y in ys]

    monkeypatch.setattr(m.lexical, "forward", lexical)
    monkeypatch.setattr(m, "_residual", lambda a, b, x, t: (x + 4, x + 3))
    monkeypatch.setattr(q, "panel_parts", project)

    def make(d):
        return m._linked_inputs(
            runner, layer, i, xs, tokens, [p + 7 for p in tokens], d
        )

    original = list(make(16))
    assert [slot for name, slot in calls if name == "ple"] == (
        [] if indexed else tokens
    )
    calls.clear()
    rows = make(32)
    for p, (x, y, f, proj) in enumerate(rows):
        assert (x, y, f, None) == original[p]
        assert proj == ((y * 7,) if indexed else (y * 7, y + 7))
        # At most the current pair is projected ahead of the causal update.
        assert calls.count(("panel", 2)) == p // 2 + 1
    assert [slot for name, slot in calls if name == "ple"] == (
        [] if indexed else tokens
    )
    assert len(calls) == tiles // 2 + (0 if indexed else tiles)


def test_attention_verifier_controls():
    options = {
        "wide": True,
        "series": True,
        "double": True,
        "quad": True,
        "octet": True,
        "attention": True,
    }
    keys = check.order(False, **options)
    assert keys == ["octet" if tag == "A" else "attention" for tag in "ABBABAAB"]
    for invalid in (
        {"wide": False},
        {"quad": False},
        {"octet": False},
        {"tiles": True},
        {"panels": True},
    ):
        with pytest.raises(ValueError):
            check.order(False, **{**options, **invalid})
    experts = ["tiled_up", "tiled_down"] * 120
    records = {
        "octet": {"experts": experts, "attention": []},
        "attention": {
            "experts": experts,
            "attention": [
                op
                for n in (1, 2, 4)
                for op in (["panel_joint"] * (3 * n) + ["panel_query"] * n) * 10
            ],
        },
    }
    check.linked_panels(records)
    records["attention"]["attention"][0] = "panel_query"
    with pytest.raises(ValueError):
        check.linked_panels(records)
    active = []
    runner = NS(
        _rust_screen=True,
        blocks={16: NS(expert_tile=8, attn_tile=16)},
        enable_suffix=lambda flag, **kwargs: active.append((flag, kwargs)),
    )
    groups = {
        name: {n: NS(expert_tile=32, attn_tile=tile) for n in (32, 64, 128)}
        for name, tile in (("octet", 16), ("attention", 32))
    }
    for name in keys:
        dash_run.select(runner, name, groups)
        assert active[-1][0] and all(active[-1][1].values())
        row = {
            "method": name,
            "attn_tiles": [runner.blocks[n].attn_tile for n in (16, 32, 64, 128)],
        }
        check.linked_widths(row)
        row["attn_tiles"][-1] = float(row["attn_tiles"][-1])
        with pytest.raises(ValueError):
            check.linked_widths(row)


def test_single_requirements(kernel):
    opts = {
        "batch_size": 1,
        "capacity": 2048,
        "rust_attn_proj": True,
        "attn_tile": 32,
        "mtp": "wide",
        "double_suffix": True,
        "rust_experts": True,
        "dflash": None,
        "engine": "stream",
    }
    generate.grouped_conditions(NS(**opts))
    for invalid in (
        {"batch_size": 2},
        {"mtp": "auto"},
        {"double_suffix": False},
        {"rust_experts": False},
        {"capacity": 4095},
        {"rust_vector_attn": True},
    ):
        with pytest.raises(ValueError, match="attn-tile"):
            generate.grouped_conditions(NS(**{**opts, **invalid}))
    m = importlib.import_module(kernel.__name__ + ".target")
    for bad in (8, 32.0, True, 32):
        with pytest.raises(ValueError, match="panel"):
            m.Block(None, 16, (), attn_tile=bad)
        with pytest.raises(ValueError, match="attn_tile"):
            kernel.load_mtp(
                "absent", depth=7, adaptive=True, wide_suffix=True, attn_tile=bad
            )


@pytest.mark.parametrize("tile", (16, 32))
@pytest.mark.parametrize("count", (2, 4, 8))
@pytest.mark.parametrize("idx", (1, 3))
def test_mixed_lexical_order(kernel, monkeypatch, tile, count, idx):
    m = importlib.import_module(kernel.__name__ + ".target")
    q = importlib.import_module(kernel.__name__ + ".qkv")
    runner = NS(prefixes={3: object()})
    layer = NS(ple=None, attn_hyper_connection=None, self_attn=None, linear_attn=None)
    tokens = list(range(count))
    xs = [p * 10 for p in tokens]
    order = []

    def lexical(r, ple, x, token, slab, *, early=None):
        assert early is None
        assert token == slab
        order.append(token)
        return x + token

    def project(op, ys, indexed):
        assert indexed == (idx == 3)
        assert len(ys) == 2
        return [(t + 3,) for t in ys]

    def mix(r, op, values):
        assert order == (tokens if idx == 1 else [])
        return [v + 1 for v in values], [v + 2 for v in values]

    monkeypatch.setattr(m.lexical, "forward", lexical)
    monkeypatch.setattr(q, "panel_parts", project)
    monkeypatch.setattr(m, "_mixed_residual", mix)
    rows = list(
        m._linked_inputs(runner, layer, idx, xs, tokens, tokens, tile, rust_mixer=True)
    )
    assert len(rows) == len(xs)
    for j, item in enumerate(rows):
        z = xs[j] + (j if idx == 1 else 0)
        assert item == (z, z + 1, z + 2, None if tile == 16 else (z + 4,))


def test_mixer_switch(kernel):
    params = {
        "batch_size": 1,
        "engine": "stream",
        "mtp": "wide",
        "dflash": None,
        "double_suffix": True,
        "capacity": 2048,
        "rust_experts": True,
        "rust_mixer": True,
    }
    generate.grouped_conditions(NS(**params))
    for bad in (
        {"double_suffix": False},
        {"rust_mixer": 1},
        {"mtp": "auto"},
        {"rust_experts": False},
        {"capacity": 4095},
    ):
        with pytest.raises(ValueError, match="rust-mixer"):
            generate.grouped_conditions(NS(**{**params, **bad}))
    m = importlib.import_module(kernel.__name__ + ".target")
    for flag in (True, 1, None):
        with pytest.raises(ValueError, match="rust_mixer"):
            kernel.load_mtp(
                "absent", depth=7, adaptive=True, wide_suffix=True, rust_mixer=flag
            )
        with pytest.raises(ValueError, match="rust_mixer"):
            m.Block(None, 16, (), rust_mixer=flag)


def test_mixer_graphs():
    active = {
        "wide": True,
        "series": True,
        "double": True,
        "quad": True,
        "octet": True,
        "attention": True,
        "mixer": True,
    }
    keys = check.order(False, **active)
    assert keys == ["attention" if k == "A" else "mixer" for k in "ABBABAAB"]
    for name in ("wide", "quad", "attention", "octet"):
        with pytest.raises(ValueError):
            check.order(False, **{**active, name: False})
    records = {}
    for label in ("attention", "mixer"):
        calls = [
            s
            for n in (32, 64, 128)
            for s in [f"mixer_down{n}", f"mixer_up{min(64, n)}"] * 81
        ]
        records[label] = {
            "experts": ["tiled_up", "tiled_down"] * 120,
            "attention": [
                q
                for n in (1, 2, 4)
                for q in (["panel_joint"] * (3 * n) + ["panel_query"] * n) * 10
            ],
            "mixer": calls if label == "mixer" else [],
        }
        row = {
            "method": label,
            "attn_tiles": [16, 32, 32, 32],
            "rust_mixer": [False] + [label == "mixer"] * 3,
        }
        check.linked_widths(row, mixer=True)
        for bad in ([True] * 4, [False, 1, 1, 1], [False, True, False, False]):
            with pytest.raises(ValueError):
                check.linked_widths({**row, "rust_mixer": bad}, mixer=True)
    check.linked_panels(records, mixer=True)
    records["mixer"]["mixer"].pop()
    with pytest.raises(ValueError):
        check.linked_panels(records, mixer=True)


def test_untimed_four_tile_guard():
    from copy import deepcopy

    # 1 initial + 24 normal + 16 + 32 + 64 + 32*8 + 7 = 400
    events = (
        [[7, 7, 7, 0]] * 3
        + [[15, 15, 15, 14], [31, 31, 31, 30], [63, 63, 63, 62]]
        + [[7, 7, 7, 0]] * 32
        + [[6, 6, 6, 0]]
    )
    proof = {"tokens": 400, "logits": "expected"}
    methods = ["octet", "attention"]
    rows = {
        key: {
            "proof": proof,
            "attn_tile": tile,
            "expert_tile": 32,
            "events": events,
            "rust_mixer": False,
        }
        for key, tile in zip(methods, (16, 32), strict=True)
    }
    check.verify64(rows, methods, proof)
    for field, bad in (
        ("proof", {"tokens": 400}),
        ("attn_tile", 32.0),
        ("expert_tile", 8),
        ("rust_mixer", True),
        ("events", [[7, 7, 7, 0]] * 49 + [[6, 6, 6, 0]]),
    ):
        z = deepcopy(rows)
        z["attention"][field] = bad
        with pytest.raises(ValueError):
            check.verify64(z, methods, proof)
    with pytest.raises(ValueError):
        check.verify64({"attention": rows["attention"]}, methods, proof)


@pytest.mark.parametrize("tiles", (2, 4, 8))
@pytest.mark.parametrize("indexed", (False, True))
def test_linked_int8_projection_ownership(kernel, monkeypatch, tiles, indexed):
    m = importlib.import_module(kernel.__name__ + ".target")
    panels = importlib.import_module(kernel.__name__ + ".int8_panel")
    i = 3 if indexed else 1
    runner = NS(
        prefixes={3: object()},
        rust_int8=True,
        front=object(),
        attention=None,
        tables=None,
    )
    layer = NS(
        ple=None,
        attn_hyper_connection=None,
        self_attn=NS(o_proj=object()),
        linear_attn=NS(out_proj=object()),
    )
    seen = []

    def projection(binding, op, ys, flag):
        assert (
            binding is runner.front
            and flag is indexed
            and op is (layer.self_attn if indexed else layer.linear_attn)
        )
        assert len(ys) == 2
        seen.append(("in", ys[0]))
        return [(y * 2,) if indexed else (y * 2, y + 1) for y in ys]

    def output(binding, op, ys):
        assert binding is runner.front and op is (
            layer.self_attn.o_proj if indexed else layer.linear_attn.out_proj
        )
        assert len(ys) == 2
        seen.append(("out", ys[0]))
        return [y + 31 for y in ys]

    def ple(runner, layer, x, token, slab, *, early=None):
        assert early is None
        assert x == token * 4 and slab == token + 7
        seen.append(("ple", token))
        return x + token

    monkeypatch.setattr(panels, "inputs", projection)
    monkeypatch.setattr(panels, "outputs", output)
    monkeypatch.setattr(m.lexical, "forward", ple)
    monkeypatch.setattr(m, "_residual", lambda a, b, x, t: (x + 3, x - 1))
    seq = list(range(tiles))
    waiting = []
    values = []
    for p, (x, y, f, proj) in enumerate(
        m._linked_inputs(
            runner, layer, i, [4 * k for k in seq], seq, [k + 7 for k in seq], 32
        )
    ):
        assert sum(tag == "in" for tag, _ in seen) == p // 2 + 1
        assert x == (4 if indexed else 5) * p
        assert f == x - 1 and y == x + 3
        assert proj == ((y * 2,) if indexed else (y * 2, y + 1))
        seen.append(("step", p))
        waiting.append((x, proj[0], f))
        if p % 2:
            values.extend(m._linked_outputs(runner, layer, i, waiting))
            waiting = []
    assert not waiting
    assert [v[1] for v in values] == [
        2 * (p * (4 if indexed else 5) + 3) + 31 for p in seq
    ]
    assert [v for tag, v in seen if tag == "ple"] == ([] if indexed else seq)
    assert [tag for tag, _ in seen if tag != "ple"] == ["in", "step", "step", "out"] * (
        tiles // 2
    )


def test_linked_int8_reject_unprepared():
    props = {
        "batch_size": 1,
        "capacity": 32768,
        "rust_int8": True,
        "attn_tile": 32,
        "mtp": "wide",
        "double_suffix": True,
        "rust_w3": True,
        "dflash": None,
        "engine": "stream",
    }
    generate.grouped_conditions(NS(**props))
    for bad in (
        {"batch_size": 2},
        {"rust_int8": False},
        {"double_suffix": False},
        {"rust_w3": False},
        {"attn_tile": 32.0},
        {"rust_vector_attn": True},
        {"capacity": 16383},
    ):
        with pytest.raises(ValueError, match="attn-tile"):
            generate.grouped_conditions(NS(**(props | bad)))


def test_linked_head_capture_scope(kernel):
    target = importlib.import_module(kernel.__name__ + ".target")
    front = kernel.front
    assert front._LINKED_VOCAB.get() is False
    with pytest.raises(ValueError), front.linked_vocab32(1):
        pytest.fail("Accepted an integer setting")
    with front.linked_vocab32():
        assert front._LINKED_VOCAB.get()
        for runner in (
            None,
            NS(head=object()),
            NS(front=None),
            NS(front=object(), model=NS(lm_head=NS(packed=NS(bits=8)))),
        ):
            with pytest.raises(ValueError, match="Linked vocabulary"):
                target.Block(runner, 32, ())
        with front.linked_vocab32(False):
            assert not front._LINKED_VOCAB.get()
        assert front._LINKED_VOCAB.get()
    assert not front._LINKED_VOCAB.get()


@pytest.mark.parametrize("layout", ["interleaved", "quad"])
@pytest.mark.parametrize("indexed", [True, False])
def test_linked_eight_stripes(kernel, monkeypatch, layout, indexed):
    target = importlib.import_module(kernel.__name__ + ".target")
    panel = importlib.import_module(kernel.__name__ + ".int8_panel")
    from torch import arange, cat

    front = kernel.front
    runner = NS(
        prefixes={3: object()},
        front=object(),
        rust_int8=True,
        attention=None,
        tables=None,
    )
    layer = NS(
        attn_hyper_connection=None,
        linear_attn=NS(in_proj_qkv=object(), in_proj_z=object(), out_proj=object()),
        self_attn=NS(q_proj=object(), o_proj=object()),
    )
    spans = list(arange(128).view(128, 1, 1).split(16))
    log = []

    def project(binding, x, *ops, interleaved=False, quad=False):
        assert binding is runner.front and interleaved and quad is (layout == "quad")
        assert x.size(0) == 128
        log.append(ops)
        return tuple(x + 20 + j for j in range(len(ops)))

    monkeypatch.setattr(panel, "project", project)
    monkeypatch.setattr(target, "_mixed_residual", lambda runner, op, xs: (xs, xs))
    idx = 3 if indexed else 2
    with front.linked_attention(layout):
        assert front._PAIRED_PANEL.get() and front._MIXED_PANEL.get()
        rows = list(
            target._linked_inputs(
                runner, layer, idx, spans, None, None, 32, rust_mixer=True
            )
        )
        assert len(rows) == 8 and len(log) == 1
        assert all(len(y) == (1 if indexed else 2) for _, _, _, y in rows)
        result = list(
            target._linked_outputs(
                runner, layer, idx, [(x, y[0], f) for x, _, f, y in rows]
            )
        )
        assert len(result) == 8 and len(log) == 2
        assert cat([y for _, y, _ in result]).flatten().tolist() == list(range(40, 168))
        assert panel._linked_flags(spans[:2]) == {}
    assert front._LINKED_LAYOUT.get() is None and not front._MIXED_PANEL.get()
    assert panel._linked_flags(spans) == {}
    with pytest.raises(ValueError), front.linked_attention(True):
        pytest.fail("Accepted a non-string layout")


def test_linked_state_scope(kernel):
    ctx = kernel.front
    assert not ctx._LINKED_STATE.get()
    with pytest.raises(TypeError), ctx.linked_state(1):
        pass
    with ctx.linked_state():
        assert ctx._LINKED_STATE.get()
        with ctx.linked_state(False):
            assert not ctx._LINKED_STATE.get()
        assert ctx._LINKED_STATE.get()
    assert not ctx._LINKED_STATE.get()
