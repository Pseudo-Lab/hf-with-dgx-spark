"""One INT8 panel per two stripes, validated against independent FP32 reductions."""

import importlib
from types import SimpleNamespace as NS

import generate
import pytest
import torch
import torch.nn.functional as F


def test_widths_and_shape_guards(kernel):
    panel = importlib.import_module(kernel.__name__ + ".int8_panel")
    assert len(set(panel.NAMES)) == 2 * len(panel.WIDTHS)
    for n in range(17, 33):
        assert n <= panel.width(n) <= n + 3
    for n in (True, 17.0, 0, 16, 33):
        with pytest.raises(ValueError):
            panel.width(n)
    with pytest.raises(ValueError, match="BF16"):
        panel.project(None, torch.zeros(32, 1, 2048, dtype=torch.bfloat16), None)
    with pytest.raises(ValueError, match="40"):
        panel.ready(NS(text=NS(layers=[]), front=None))
    for profile, flags in (("ring-mid", {"rust_w3": True}), ("microscale", {})):
        args = dict(
            batch_size=17,
            attn_tile=32,
            engine="stream",
            capacity=2048,
            profile=profile,
            mtp=None,
            dflash=None,
            **flags,
        )
        generate.grouped_conditions(NS(**args))
        for bad in (
            {"batch_size": 16},
            {"batch_size": 1},
            {"rust_vector_attn": True},
            {"batch_size": 129},
        ):
            with pytest.raises(ValueError, match="attn-tile"):
                generate.grouped_conditions(NS(**(args | bad)))


@pytest.mark.parametrize("indexed", [True, False])
def test_paired_stripes_keep_every_local_state(kernel, monkeypatch, indexed):
    b = importlib.import_module(kernel.__name__ + ".batch")
    runner = NS(prefixes={3} if indexed else set(), front=object())
    owner = NS()
    layer = NS(linear_attn=owner, self_attn=owner)
    calls = []

    def before(parts, i, layer, values):
        return values, values, values

    def inputs(binding, op, ys, flag):
        assert op is owner and indexed == flag and binding is runner.front
        calls.append(sum(map(len, ys)))
        return [(x + 1,) if indexed else (x + 1, x + 2) for x in ys]

    def linear(parts, i, op, ys, projected, *, panel):
        assert panel and not indexed
        assert all(
            torch.equal(x, q - 1) and torch.equal(x + 2, z) and torch.equal(part, x)
            for part, x, (q, z) in zip(parts, ys, projected, strict=True)
        )
        return [x + 3 for x in ys]

    def apply(parts, i, op, ys, angles, projected, *, panel):
        assert panel and indexed
        assert all(
            torch.equal(x, q - 1) and torch.equal(x, a) and torch.equal(x, p)
            for x, (q,), a, p in zip(ys, projected, angles, parts, strict=True)
        )
        return [x + 3 for x in ys]

    def final(r, op, values, zs, fs):
        assert r is runner and op is layer
        assert all(
            torch.equal(x + 3, z) and torch.equal(f, x)
            for x, z, f in zip(values, zs, fs, strict=True)
        )
        return values

    monkeypatch.setattr(b, "_attn_inputs", before)
    monkeypatch.setattr(b.int8_panel, "inputs", inputs)
    monkeypatch.setattr(b, "_indexed_many", apply)
    monkeypatch.setattr(b, "_linear_many", linear)
    monkeypatch.setattr(b, "_post_attention", final)
    monkeypatch.setattr(b, "_step", lambda parts, i, op, v, angles: v)
    for n in range(17, 129):
        calls.clear()
        groups, stripes = b._layout(n)
        values = torch.arange(n)
        parts = tuple(values[s] for s in groups)
        group = NS(
            runner=runner, stripes=stripes, parts=parts, int8_tile=True, attn_tile=32
        )
        assert torch.equal(
            torch.cat(list(b._steps(group, 3, layer, parts, parts))), values
        )
        assert len(calls) == len(stripes) // 2 and all(
            17 <= size <= 32 for size in calls
        )


def test_paired_panel_scope(kernel):
    front = importlib.import_module(kernel.__name__ + ".front")
    panel = importlib.import_module(kernel.__name__ + ".int8_panel")
    # Independent 32-row and interleaved 128-row panels have different
    # launch geometry. Check the full inventory and its order.
    assert panel.PAIRED == ("panel_i8_paired_2048_32", "panel_i8_paired_4096_32")
    assert panel.MIXED == (
        "panel_i8_mixed_2048_32",
        "panel_i8_mixed_2048_128",
        "panel_i8_mixed_4096_32",
        "panel_i8_mixed_4096_128",
    )
    for value in (1, None, "mixed"):
        with pytest.raises(ValueError), front.paired_panel(mixed=value):
            pytest.fail("Non-boolean operand switch")
    with pytest.raises(ValueError), front.paired_panel(False, mixed=True):
        pytest.fail("Non-paired narrowing")
    with front.paired_panel(mixed=True):
        assert front._MIXED_PANEL.get()
        with front.paired_panel():
            assert not front._MIXED_PANEL.get()
        assert front._MIXED_PANEL.get()
    assert not front._MIXED_PANEL.get()
    assert not front._PAIRED_PANEL.get()
    with pytest.raises(RuntimeError), front.paired_panel():
        assert front._PAIRED_PANEL.get()
        with front.paired_panel(False):
            assert not front._PAIRED_PANEL.get()
        assert front._PAIRED_PANEL.get()
        raise RuntimeError
    assert not front._PAIRED_PANEL.get()
    with pytest.raises(ValueError, match="boolean"), front.paired_panel(1):
        pytest.fail("Accepted an integer")


@pytest.mark.parametrize(
    ("mixed", "interleaved", "quad"),
    [
        (False, False, False),
        (True, False, False),
        pytest.param(True, True, False, id="interleaved"),
        pytest.param(True, True, True, id="quad"),
    ],
)
def test_paired_panel_replay(gb10, same, mixed, interleaved, quad):
    panel = importlib.import_module(gb10.__name__ + ".int8_panel")
    mod = panel.signed
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)

    def matrix(shape):
        w = mod.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.0001, 0.25)
        w.scale.view(torch.int16).flatten()[-6:] = torch.tensor(
            [1, 2, 1023, 1024, 1025, 0x7BFF], device=device, dtype=torch.int16
        )
        mod.symmetric.transform(w, fragments=False)
        return gb10.PackedLinear(w).eval()

    q, z, o = map(matrix, (mod.Q, mod.Z, mod.OUT))
    stream = torch.cuda.Stream()
    for k, ops in ((2048, (q, z)), (2048, (q,)), (4096, (o,))):
        width = 128 if interleaved else 32
        x = torch.randn(width, 1, k, device=device, dtype=torch.bfloat16)
        x[1] = -x[0]
        x[2].fill_(-0.0)
        x[3, :, ::16] *= 2**17
        x[4, :, 1::16] *= 2**-50
        x[5].zero_()
        x[5, :, -1] = 1
        x[6] *= 2.0**-132
        x[7] *= 2.0**-123
        y = x.roll(9, 0).neg()
        targets = []
        for op in ops:
            weight = op.packed.reference().view(-1, k)
            targets.append(
                [torch.cat([F.linear(t, weight) for t in a.split(1)]) for a in (x, y)]
            )
        if interleaved:
            for size in (8, 32, 96, 127):
                with pytest.raises(ValueError, match="exactly 128"):
                    panel.project(binding, x[:size], *ops, interleaved=True, quad=quad)
        if quad:
            for wrong, shared in ((1, True), (None, True), (True, False)):
                with pytest.raises(ValueError, match="Four-channel"):
                    panel.project(binding, x, *ops, interleaved=shared, quad=wrong)
        for n in (128,) if interleaved else range(28, 33):
            raw = x[:n].clone()
            stream.wait_stream(torch.cuda.current_stream())
            with gb10.front.paired_panel(mixed=mixed):
                with torch.cuda.stream(stream):
                    panel.project(
                        binding, raw, *ops, interleaved=interleaved, quad=quad
                    )
                graph = torch.cuda.CUDAGraph()
                with (
                    gb10.front.observe(graph_only=True) as names,
                    torch.cuda.graph(graph, stream=stream),
                ):
                    dst = panel.project(
                        binding, raw, *ops, interleaved=interleaved, quad=quad
                    )
                prefix = "z_" if len(ops) > 1 else ""
                family = "mixed" if mixed else "paired"
                if quad:
                    family = "query" if not prefix and k == 2048 else "quad"
                name = (
                    f"panel_i8_{family}_{k}_{width}" if n > 28 else f"panel_i8_{k}_28"
                )
                assert names == [prefix + name]
            torch.cuda.current_stream().wait_stream(stream)
            for j, data in enumerate((x, y)):
                raw.copy_(data[:n])
                for v in dst:
                    v.view(torch.int16).fill_(-1)
                graph.replay()
                for ref, got in zip(targets, dst, strict=True):
                    same(got, ref[j][:n])
            del dst, graph


def test_panel_on_all_widths(gb10, same):
    panel = importlib.import_module(gb10.__name__ + ".int8_panel")
    mod = panel.signed
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)

    def matrix(shape):
        w = mod.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.0001, 0.25)
        w.scale.view(torch.int16).flatten()[:6] = torch.tensor(
            [1, 2, 1023, 1024, 1025, 0x7BFF], device=device, dtype=torch.int16
        )
        mod.symmetric.transform(w, fragments=False)
        return gb10.PackedLinear(w).eval()

    q, z, o = map(matrix, (mod.Q, mod.Z, mod.OUT))
    for k, ops in ((2048, (q, z)), (4096, (o,))):
        x = torch.randn(32, 1, k, device=device, dtype=torch.bfloat16)
        x[1] = -x[0]
        x[2].fill_(-0.0)
        x[3, :, ::16] *= 2**17
        x[4, :, 1::16] *= 2**-50
        expected = []
        for op in ops:
            weight = op.packed.reference().view(-1, k)
            expected.append(torch.cat([F.linear(t, weight) for t in x.split(1)]))
        for n in range(17, 33):
            ys = panel.project(binding, x[:n], *ops)
            for got, ref in zip(ys, expected, strict=True):
                same(got, ref[:n])
            if k == 2048:
                same(panel.project(binding, x[:n], q)[0], expected[0][:n])
        with pytest.raises(ValueError):
            panel.project(binding, x[:16], *ops)
        with pytest.raises(ValueError):
            panel.project(binding, x[:, 0].T.contiguous().T.unsqueeze(1), *ops)
        with pytest.raises(ValueError):
            panel.project(binding, x, ops[0], q)
        ops[0].train()
        with pytest.raises(ValueError, match="captured"):
            panel.project(binding, x, *ops)
        ops[0].eval()


@pytest.mark.parametrize(
    "profile,mixer",
    (
        (None, False),
        ("ring-mid", False),
        ("microscale", False),
        ("ring-mid", True),
        ("microscale", True),
    ),
)
def test_full_crossover(profile, mixer):
    import int8_panel_check as audit

    records = [{"output_sha256": f"{i:064x}"} for i in range(128)]
    for slots in audit.SLOTS:
        runs = []
        for j, tile in enumerate(
            audit.order(profile is not None and not mixer, mixer=mixer)
        ):
            ids = list(range(slots))
            if j >= 2:
                ids.reverse()
            calls = audit.graph_calls(slots, tile, profile, mixer=mixer)
            if mixer:
                active = tile == "shared"
                pair = [f"mixer_i8_down{64 if slots == 50 else 128}", "mixer_i8_up64"]
                assert [k for k in calls if k.startswith("mixer_")] == pair * (
                    81 if active else 0
                )
                assert [
                    k for k in calls if not k.startswith("mixer_")
                ] == audit.graph_calls(slots, 32, profile)
            elif profile is None:
                assert len(calls) == (0 if tile == 16 else 160 if slots == 50 else 320)
            else:
                fmt = "w3" if profile == "ring-mid" else "p4"
                fmt += "_tiles" if tile == 32 else ""
                assert calls[-2:] == [fmt + "_up", fmt + "_down"]
                assert len(calls) == (240 if slots == 50 else 400)
            runs.append(
                {
                    "tile": tile,
                    "width": slots,
                    "prefill": audit.queue.GROUP,
                    "calls": calls,
                    "order": ids,
                    "outputs": [records[i]["output_sha256"] for i in ids],
                    "proof": audit.ev.fingerprint([records[i] for i in ids]),
                    "first_ns": 10,
                    "decode_ns": 50 if tile in (32, "shared") else 100,
                    "total_ns": 120,
                    "setup_ns": 100,
                    "peak": 34000000,
                }
            )
        rates = audit.crossover(runs, slots, records, profile, mixer=mixer)
        assert rates["decode_gain"] == 2 and rates["all_gain"] == 1
        runs[1]["calls"].pop()
        with pytest.raises(ValueError, match="graph"):
            audit.crossover(runs, slots, records, profile, mixer=mixer)
        runs[1]["calls"] = audit.graph_calls(slots, 32, profile)
        runs[3]["proof"] = runs[0]["proof"]
        with pytest.raises(ValueError, match="graph"):
            audit.crossover(runs, slots, records, profile)


def test_prepared_int8_scope(monkeypatch):
    """Width 128 reuses restored weights. Smaller graphs keep ordinary INT8."""
    from pathlib import Path

    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    kernel = importlib.import_module("gb10_qwen4_lowbit")
    front = kernel.front
    target = importlib.import_module(kernel.__name__ + ".target")
    bf = importlib.import_module(kernel.__name__ + ".bf16_panel")
    signed = importlib.import_module(kernel.__name__ + ".int8_panel")
    owner = object()
    runner = NS(rust_int8=True, front=object(), _bf16_panels=owner, prefixes={})
    op = NS(out_proj=object(), in_proj_qkv=object(), in_proj_z=object())
    layer = NS(linear_attn=op, attn_hyper_connection=object())
    chunks = torch.arange(128, dtype=torch.bfloat16).reshape(128, 1, 1).split(16)
    hits = []

    def wide(binding, x, *ops, prepared=None):
        assert binding is runner.front and prepared is owner and x.size(0) == 128
        hits.append(("wide", len(ops)))
        return tuple(x for _ in ops)

    def small_in(binding, op, vals, indexed):
        hits.append(("small", len(vals)))
        return [(t, t) for t in vals]

    def small_out(binding, op, vals):
        hits.append(("small", len(vals)))
        return vals

    monkeypatch.setattr(target, "_mixed_residual", lambda runner, op, xs: (xs, xs))
    monkeypatch.setattr(bf, "_project", wide)
    monkeypatch.setattr(signed, "inputs", small_in)
    monkeypatch.setattr(signed, "outputs", small_out)
    for layout, enabled in (("interleaved", True), ("quad", 1), ("quad", None)):
        with (
            pytest.raises(ValueError),
            front.linked_attention(layout, prepared=enabled),
        ):
            pytest.fail("Invalid prepared profile")
    assert not front._PREPARED_INT8.get()
    with front.linked_attention("quad", prepared=True):
        assert front._PREPARED_INT8.get()
        for n in (2, 8):
            rows = chunks[:n]
            inputs = list(
                target._linked_inputs(
                    runner, layer, 2, rows, None, None, 32, rust_mixer=True
                )
            )
            assert len(inputs) == n
            out = list(
                target._linked_outputs(runner, layer, 2, [(x, x, x) for x in rows])
            )
            assert torch.equal(torch.cat([z[1] for z in out]), torch.cat(rows))
        with front.linked_attention("quad"):
            assert not front._PREPARED_INT8.get()
        assert front._PREPARED_INT8.get()
    assert not front._PREPARED_INT8.get()
    assert hits == [("small", 2), ("small", 2), ("wide", 2), ("wide", 1)]


def test_prepared_int8_replay(gb10, same, monkeypatch):
    panel = importlib.import_module(gb10.__name__ + ".int8_panel")
    bf = importlib.import_module(gb10.__name__ + ".bf16_panel")
    mod = panel.signed
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)
    assert binding is not None

    def op(shape):
        w = mod.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.0001, 0.25)
        w.scale.view(torch.int16).flatten()[-6:] = torch.tensor(
            [1, 2, 1023, 1024, 1025, 0x7BFF], device=device, dtype=torch.int16
        )
        mod.symmetric.transform(w, fragments=False)
        return gb10.PackedLinear(w).eval()

    q, z, o = map(op, (mod.Q, mod.Z, mod.OUT))
    decode = mod.symmetric.restore

    def broken(t):
        data = decode(t)
        data.view(torch.int16).flatten()[-1] ^= 1
        return data

    with monkeypatch.context() as patch:
        patch.setattr(mod.symmetric, "restore", broken)
        with pytest.raises(RuntimeError, match="Lost BF16"):
            bf._Prepared((q,), signed=True)
    cache = bf._Prepared((q, z, o), signed=True)
    assert cache.nbytes == 2 * sum(v.packed.low.numel() for v in (q, z, o))
    for v in (q, z, o):
        w = cache.get(v, device)
        same(
            w.permute(0, 2, 3, 1, 5, 6, 4).reshape(v.packed.shape), v.packed.reference()
        )
    stream = torch.cuda.Stream()
    for k, ops, name in (
        (2048, (q, z), "joint"),
        (2048, (q,), "query"),
        (4096, (o,), "out"),
    ):
        x = torch.randn((128, 1, k), device=device, dtype=torch.bfloat16)
        x[0].zero_()
        x[1].fill_(-0.0)
        x[2] *= 2.0**-132
        x[3] *= 2.0**-123
        x[4, :, ::8] *= 2.0**17
        alt = x.roll(19, 0).neg()
        actual = x.clone()
        stream.wait_stream(torch.cuda.current_stream())
        with gb10.front.linked_attention("quad", prepared=True):
            with pytest.raises(ValueError, match="Missing prepared"):
                bf._project(binding, actual, *ops)
            with torch.cuda.stream(stream):
                bf._project(binding, actual, *ops, prepared=cache)
            graph = torch.cuda.CUDAGraph()
            with (
                gb10.front.observe(graph_only=True) as called,
                torch.cuda.graph(graph, stream=stream),
            ):
                dst = bf._project(binding, actual, *ops, prepared=cache)
        assert called == ["i8_prepared_" + name + "128"]
        torch.cuda.current_stream().wait_stream(stream)
        with gb10.front.linked_attention("quad"):
            for source in (x, alt):
                actual.copy_(source)
                gold = panel.project(binding, source, *ops, interleaved=True, quad=True)
                for y in dst:
                    y.view(torch.int16).fill_(-1)
                graph.replay()
                for y, old, v in zip(dst, gold, ops, strict=True):
                    weight = v.packed.reference().view(-1, k)
                    ref = torch.cat([F.linear(t, weight) for t in source.split(1)])
                    same(y, ref)
                    same(y, old)
        del graph, dst
