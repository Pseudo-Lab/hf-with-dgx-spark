"""Chronological n-gram histories, filtered residuals and all rollback prefixes."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "engine,cap,batch", [("classic", 4096, 1), ("stream", 2048, 1), ("stream", 4096, 2)]
)
def test_striped_options(kernel, engine, cap, batch):
    import generate

    args = SimpleNamespace(
        engine=engine, capacity=cap, rust_striped_k=True, batch_size=batch
    )
    model = SimpleNamespace(_gb10_dense="extended")
    with pytest.raises(ValueError, match="Striped K"):
        generate.options(kernel, model, args)


def _config():
    from transformers import Qwen4MoeTextConfig

    return Qwen4MoeTextConfig(
        vocab_size=248320,
        eos_token_id=248044,
        hidden_size=2048,
        ngram_vocab_size_base=255,
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        hc_count=4,
        ple_embed_dim=2048,
        ple_layer_ids=[1],
    )


@pytest.mark.parametrize("stream,batch", [(False, 1), (True, 2), (True, 16)])
def test_options(kernel, stream, batch):
    import generate

    args = SimpleNamespace(
        engine="stream" if stream else "classic", rust_ple=True, batch_size=batch
    )
    model = SimpleNamespace(_gb10_dense="extended")
    with pytest.raises(ValueError, match="Rust PLE"):
        generate.options(kernel, model, args)


def test_expected_hash(kernel):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
    )

    # Each possible EOS arrangement in a ten-token sequence. The next 8
    # positions all have a full two-token history. Include the other stop
    # token, which is an ordinary token in this specific n-gram hash.
    e = Qwen4MoeTextNGramEmbedding(_config(), 2048, 1)
    indices = torch.arange(1024)[:, None]
    positions = torch.arange(10)
    values = torch.tensor([0, 248046, 248319, 79])
    seq = torch.where(
        ((indices >> positions) & 1) == 1, 248044, values[(indices + positions) % 4]
    )
    a, b, c = seq[:, 2:], seq[:, 1:-1], seq[:, :-2]
    m = e.layer_multipliers
    h = (a * m[0]) ^ (b * m[1])
    mixed = torch.stack(
        [h, h ^ (torch.where(b == 248044, b, c) * m[2])], -1
    ).repeat_interleave(8, dim=-1)
    expected = mixed % e.ngram_heads_vocab_sizes + e.ngram_heads_offsets
    for t in range(8):
        full = seq[:, : t + 3]
        shifts = [e._shift_right_ignore_eos(full, i)[:, -1:] for i in range(3)]
        pair = shifts[0] * m[0] ^ shifts[1] * m[1]
        target = torch.cat(
            (pair.expand(-1, 8), (pair ^ (shifts[2] * m[2])).expand(-1, 8)), 1
        )
        assert torch.equal(
            expected[:, t], target % e.ngram_heads_vocab_sizes + e.ngram_heads_offsets
        )


def _state(cfg, windows):
    from transformers import DynamicCache

    cache = DynamicCache(config=cfg)
    for i, t in enumerate(windows, 1):
        cache.update_conv_state(t, 1, state_idx=i, conv_kernel_size=t.size(-1))
    return cache


def _ops(kernel):
    front = importlib.import_module(kernel.__name__ + ".front")
    binding = front.qualify(torch.empty(1, device="cuda").device)
    assert binding is not None
    return front, binding, importlib.import_module(kernel.__name__ + ".ple")


@pytest.fixture(scope="module")
def attention():
    from kernels import get_local_kernel

    return get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )


@pytest.mark.parametrize("n", [2, 4, 16])
def test_serial_fold(gb10, same, attention, n):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

    _, _, ple = _ops(gb10)
    with torch.device("cuda"):
        norms = [Qwen4MoeTextRMSNorm(8192, 2048).eval().bfloat16() for _ in range(3)]
    for norm in norms:
        norm.weight.normal_()
    layer = SimpleNamespace(norm_key=norms[0], norm_query=norms[1], norm_conv=norms[2])
    # A batch reduction may agree on random BF16 outputs but perturb
    # the last rounded value written into the next token's history.
    for i in range(16):
        x = torch.randn(n, 1, 8192, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(n, 1, 10240, device=x.device, dtype=x.dtype)
        if i % 2:
            x[..., ::3] *= 2**-8
            y[..., ::7] *= 2**6
        z, states = ple._gate(attention, layer, x, y)
        keys, values = y.split((8192, 2048), -1)
        for norm, source in zip(norms, (keys, x, z), strict=True):
            expected = torch.cat([norm(t) for t in source.split(1)])
            same(ple._norm(attention, source, norm.weight), expected)
        ref = []
        for h, k, v in zip(x.split(1), keys.split(1), values.split(1), strict=True):
            dot = (layer.norm_key(k) * layer.norm_query(h)).view(1, 1, 4, 2048)
            score = dot.sum(-1, keepdim=True) / math.sqrt(2048)
            gate = score.abs().clamp_min(1e-6).sqrt() * score.sign()
            ref.append((gate.sigmoid() * v.unsqueeze(-2)).flatten(-2))
        same(z, torch.cat(ref))
        same(states, torch.cat([layer.norm_conv(t) for t in ref]))


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 16])
def test_capture_and_rollback(gb10, same, width, attention):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

    front, binding, ple = _ops(gb10)
    lex = importlib.import_module(gb10.__name__ + ".lexical")
    cfg = _config()
    with torch.device("cuda"):
        layer = Qwen4MoeTextPLELayer(cfg, 1, 0).bfloat16().eval()
    ple.qualify(layer, binding)
    with attention.integration._replace(layer.norm_conv, attention.norm.rms):
        ple.qualify(layer, binding, attention=attention)
        with pytest.raises(ValueError, match="frozen"):
            ple.qualify(layer, binding)
    patterns = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    table = torch.nn.functional.silu(patterns)
    x = torch.randn((width, 1, 8192), device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(248320, (width, 1), device=x.device)
    windows = (
        torch.randn((1, 8192, 9), device=x.device, dtype=x.dtype),
        ids.new_tensor([[248044, 11]]),
    )

    def setup(rust):
        return SimpleNamespace(
            private=_state(cfg, windows),
            tables=(table,),
            front=binding,
            rust_ple=rust,
            attention=attention,
        )

    fast = setup(True)
    # A 16-row interior slab must preserve a snapshot even at its end.
    count = width if width == 16 else width - 1

    def step(runner):
        undo = [[] for _ in range(count)]
        return lex.forward(runner, layer, x, ids, undo), undo

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(fast)
        graph = torch.cuda.CUDAGraph()
        with front.observe() as hits, torch.cuda.graph(graph, stream=stream):
            y, changes = step(fast)
        assert hits == ["ple_grams", "ple_residual"]
        for j in range(5):
            ids.random_(248320)
            ids[j % 3 :: 3] = 248044
            if j == 1:
                ids.fill_(248046)
            if j == 2:
                ids.fill_(248044)
            x.normal_()
            windows[0].normal_()
            windows[1].random_(248320)
            if j > 2:
                windows[1][0, -1] = 248044
            for i, t in enumerate(windows, 1):
                fast.private.get_conv_state(1, i).copy_(t)
            slow = setup(False)
            ref, saved = step(slow)
            graph.replay()
            same(y, ref)
            for i in (1, 2):
                same(
                    fast.private.get_conv_state(1, i), slow.private.get_conv_state(1, i)
                )
            for a, b in zip(changes, saved, strict=True):
                assert len(a) == len(b) == 2
                for (dst, row), (_, expected) in zip(a, b, strict=True):
                    assert (
                        row.untyped_storage().data_ptr()
                        != dst.untyped_storage().data_ptr()
                    )
                    dst.copy_(row)
                    same(dst, expected)
    torch.cuda.current_stream().wait_stream(stream)


def test_residual_bits(gb10, same):
    _, binding, ple = _ops(gb10)
    p = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    table = torch.nn.functional.silu(p)
    x = p.view(8, 1, 8192)
    w = torch.zeros((8192, 1, 4), device=x.device, dtype=x.dtype)
    w[:, :, 3] = 1
    whole = torch.zeros((1, 8192, 17), device=x.device, dtype=x.dtype)
    whole[:, :, 9:] = x.view(8, -1).T
    z = torch.zeros_like(x)
    y = ple._residual(binding, whole, w, table, z, z)
    v = torch.nn.functional.conv1d(whole, w, groups=8192, dilation=3)
    ref = torch.nn.functional.silu(v).transpose(1, 2).reshape_as(z)
    same(y, z + (z + ref))
    with pytest.raises(ValueError, match="contiguous"):
        ple._residual(binding, whole[:, :, :16], w, table, z, z)


def test_bad_layout(gb10):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

    _, binding, ple = _ops(gb10)
    with torch.device("cuda"):
        layer = Qwen4MoeTextPLELayer(_config(), 1, 0).bfloat16().eval()
    with pytest.raises(ValueError, match="history"):
        ple._grams(
            binding,
            torch.zeros((1, 4), device="cuda", dtype=torch.int32),
            layer.ple_embedding,
        )
    layer.norm_conv.eps = 1e-5
    with pytest.raises(ValueError, match="frozen"):
        ple.qualify(layer, binding)
    layer.norm_conv.eps = 1e-6
    layer.ple_embedding.ngram_heads_vocab_sizes[0] = 0
    with pytest.raises(ValueError, match="hash"):
        ple.qualify(layer, binding)
    layer.conv1d.dilation = (1,)
    with pytest.raises(ValueError, match="frozen"):
        ple.qualify(layer, binding)


@pytest.mark.parametrize("width", [32, 64, 96, 128])
def test_group_history(gb10, same, attention, width):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

    _, binding, _ = _ops(gb10)
    group = importlib.import_module(gb10.__name__ + ".group_ple")
    lex = importlib.import_module(gb10.__name__ + ".lexical")
    cfg = _config()
    with torch.device("cuda"):
        layer = Qwen4MoeTextPLELayer(cfg, 1, 0).bfloat16().eval()
    patterns = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    runner = SimpleNamespace(
        tables=(torch.nn.functional.silu(patterns),),
        front=binding,
        device=patterns.device,
        attention=attention,
        text=SimpleNamespace(layers=(None, SimpleNamespace(ple=layer))),
    )
    ids = torch.randint(248320, (width, 1), device="cuda")
    prev = torch.randint(248320, (width, 2), device=ids.device)
    prev[:4, 0] = 248044
    prev[2:6, 1] = 248044
    prev[12:17, 1] = 248046
    h = torch.randn(width, 8192, 9, device=ids.device, dtype=patterns.dtype)

    def make():
        return [
            SimpleNamespace(private=_state(cfg, (b.clone(), a.clone())))
            for a, b in zip(prev.split(1), h.split(1), strict=True)
        ]

    old, new = make(), make()
    with pytest.raises(ValueError, match="distinct"):
        group.Rows(runner, [new[0]] * width)
    plan = group.Rows(runner, new)
    owner = SimpleNamespace(
        runner=runner, slots=new, tokens=ids, part_sizes=(8,) * (width // 8)
    )
    x = torch.randn(width, 1, 8192, device=ids.device, dtype=h.dtype)

    def reference():
        return torch.cat(
            [
                lex.independent(old[i : i + 8], layer, x[i : i + 8], ids[i : i + 8])
                for i in range(0, width, 8)
            ]
        )

    def candidate():
        return torch.cat(plan.forward(owner, layer, x.split(8)))

    def histories(slots, i):
        return torch.cat([s.private.get_conv_state(1, i) for s in slots])

    same(reference(), candidate())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = candidate()
    for j in range(12):
        ids.random_(0, 248320)
        ids[j] = 248044
        ids[width - 1 - j] = 248046
        x.normal_()
        x[j].fill_(-0.0)
        if j == 5:
            # Refill one slot using the existing views without disturbing any other.
            for slots in (old, new):
                slots[3].private.get_conv_state(1, 1).zero_()
                slots[3].private.get_conv_state(1, 2).fill_(248044)
        want = reference()
        graph.replay()
        same(y, want)
        for i in (1, 2):
            same(histories(old, i), histories(new, i))
    with pytest.raises(RuntimeError, match="slot"):
        plan.check(list(reversed(new)))
    new[0].private.layers[1].conv_states[2] = new[1].private.get_conv_state(1, 2)
    with pytest.raises(RuntimeError, match="slot"):
        plan.check(new)


def test_group_boundaries(gb10):
    mod = importlib.import_module(gb10.__name__ + ".batch")
    runner = SimpleNamespace(capacity=2048)
    for n, mixer, tile, option in (
        (32, True, 32, 1),
        (31, True, 32, True),
        (32, False, 32, True),
        (32, True, 16, True),
    ):
        with pytest.raises(ValueError, match="Grouped PLE"):
            mod.Batch(runner, n, rust_mixer=mixer, attn_tile=tile, group_ple=option)
