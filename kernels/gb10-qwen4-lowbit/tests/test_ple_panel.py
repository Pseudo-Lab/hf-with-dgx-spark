"""Test 32-row CUDA Rust PLE against the same ordered 16-row dot products."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def module(api, name):
    return importlib.import_module(api.__name__ + "." + name)


def weights(d):
    def part(n):
        w = torch.randn((n, 2048), device=d, dtype=torch.bfloat16)
        w[:12].zero_()
        w[:12, 0].view(torch.int16).copy_(
            torch.tensor(
                [
                    0,
                    -32768,
                    1,
                    -32767,
                    127,
                    -32641,
                    128,
                    -32640,
                    16256,
                    -16512,
                    16384,
                    -16384,
                ],
                device=d,
                dtype=torch.int16,
            )
        )
        return SimpleNamespace(weight=w)

    return SimpleNamespace(key_proj=part(8192), value_proj=part(2048))


def oracle(api, layer, x):
    proj = module(api, "lexical").projections
    return torch.cat(
        [proj(v, layer.key_proj.weight, layer.value_proj.weight) for v in x.split(16)]
    )


def test_binding(gb10, same):
    p = module(gb10, "ple_panel")
    d = torch.device("cuda", torch.cuda.current_device())
    layer = weights(d)
    binding = gb10.front.qualify(d)
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(layers=[None, SimpleNamespace(ple=layer)])
        )
    )
    assert p.prepare(model, binding, True) is None
    with gb10.linked_ple():
        with pytest.raises(RuntimeError), gb10.linked_ple():
            pass
        with pytest.raises(ValueError):
            p.prepare(model, binding, False)
        panel = p.prepare(model, binding, True)
    assert not p._ENABLED.get() and panel.ready(layer)
    assert panel.data.nbytes == 41943040
    x = torch.randn((32, 1, 2048), device=d, dtype=torch.bfloat16)
    x[0].fill_(1)
    x[1].fill_(-1)
    x[2].fill_(-0.0)
    x[3].view(torch.int16).fill_(1)
    y = panel.project(layer, x)
    same(y, oracle(gb10, layer, x))
    w = layer.key_proj.weight
    assert w.is_inference()
    w[0, 0] = -0.0
    assert not panel.ready(layer)
    w[0, 0] = 0.0
    assert panel.ready(layer)
    layer.key_proj.weight = w.clone()
    assert not panel.ready(layer)
    with pytest.raises(ValueError):
        panel.project(layer, x)
    layer.key_proj.weight = w
    shifted = x.new_empty(x.numel() + 1)[1:].view_as(x)
    for bad in (
        x.float(),
        x[::2],
        x[:31],
        x[:16],
        x.view(32, 2048),
        shifted,
        x._neg_view(),
    ):
        with pytest.raises(ValueError):
            panel.project(layer, bad)
    with torch.inference_mode(False):
        panel.data[0, 0, 0, 0, 0].add_(1)
    assert not panel.ready(layer)
    with pytest.raises(ValueError):
        panel.project(layer, x)


def test_full_widths(gb10, same):
    p = module(gb10, "ple_panel")
    d = torch.device("cuda", torch.cuda.current_device())
    layer = weights(d)
    panel = p._Panel(layer, gb10.front.qualify(d))
    stream = torch.cuda.Stream()
    for n in (32, 64, 128, 256, 512):
        x = torch.randn((n, 1, 2048), device=d, dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with (
            gb10.front.observe(graph_only=True) as calls,
            torch.cuda.graph(graph, stream=stream),
        ):
            y = panel.project(layer, x)
        assert calls == ["ple_project32"]
        for i in range(3):
            x.normal_()
            x[i, 0, :64].view(torch.int16).fill_(i)
            if i == 0:
                x[0].zero_()
            y.fill_(float("nan"))
            graph.replay()
            same(y, oracle(gb10, layer, x))
        graph.reset()


def test_grams(gb10, same):
    p = module(gb10, "ple_panel")
    e = module(gb10, "early_grams")
    d = torch.device("cuda", torch.cuda.current_device())
    layer = weights(d)
    table = gb10.trellis.Table(32, 3, d)
    table.weight.random_(-32768, 32768)
    table.high.random_(0, 256)
    table.scale.fill_(0.2)
    history = torch.tensor([[4, 9]], device=d)
    emb = layer.ple_embedding = SimpleNamespace(
        ngram_embedding=table,
        layer_multipliers=torch.tensor([1, 3, 5], device=d),
        ngram_heads_vocab_sizes=torch.full((16,), 2, device=d, dtype=torch.long),
        ngram_heads_offsets=torch.arange(16, device=d) * 2,
    )
    binding = gb10.front.qualify(d)
    runner = SimpleNamespace(
        front=binding,
        rust_ple=True,
        device=d,
        text=SimpleNamespace(layers=[None, SimpleNamespace(ple=layer)]),
        private=SimpleNamespace(get_conv_state=lambda i, j: history),
        ple_panel=p._Panel(layer, binding),
    )
    ids = torch.arange(64, device=d).view(-1, 1)
    assert e.begin(runner, ids[:16], 0) is None
    with pytest.raises(ValueError):
        e.begin(runner, ids, 1)
    with pytest.raises(ValueError), gb10.ahead_grams():
        e.begin(runner, ids, 0)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state = e.begin(runner, ids, 0)
        assert state.projected
        out = torch.cat([state.take(layer, 16) for _ in range(4)])
        state.finish()
    for i in (0, 7, 17, 31, 63):
        ids[i] = 248044
        seq = torch.cat((history, ids.view(1, -1)), 1)
        keys = torch.cat(
            [
                p.ple._grams(binding, seq[:, s : s + 18].contiguous(), emb)
                for s in range(0, 64, 16)
            ]
        )
        rows = table(keys).view(64, 1, 2048)
        graph.replay()
        same(out, oracle(gb10, layer, rows))
        assert history.tolist() == [[4, 9]]
    graph.reset()
