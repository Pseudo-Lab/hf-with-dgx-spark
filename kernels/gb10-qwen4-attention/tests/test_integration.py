from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


def test_unknown_features(kernel):
    with pytest.raises(ValueError), kernel.optimize(torch.nn.Identity(), {"unknown"}):
        pass
    with (
        pytest.raises(ValueError),
        kernel.optimize(torch.nn.Identity(), {"qsa"}, graphs=True),
    ):
        pass


@torch.inference_mode()
def test_scoped_adapter_restore(gb10):
    cfg = m.Qwen4MoeTextConfig()
    first, other = [
        m.Qwen4MoeTextGatedResidual(cfg).bfloat16().cuda().eval() for _ in range(2)
    ]
    original = first.forward
    untouched = other.forward
    with pytest.raises(RuntimeError, match="synthetic"), gb10.optimize(first):
        assert first.forward != original
        assert other.forward == untouched
        raise RuntimeError("synthetic")
    assert first.forward == original
    assert "forward" not in vars(first)
    first.forward = original
    with gb10.optimize(first, {"residual"}):
        assert first.hc_norm.forward.__self__ is first.hc_norm
    assert first.forward is original
    first.train()
    with gb10.optimize(first):
        assert first.forward is original


@torch.inference_mode()
def test_graph_ownership_and_hooks(gb10, same):
    layer = m.Qwen4MoeTextGatedResidual(m.Qwen4MoeTextConfig()).bfloat16().cuda().eval()
    x = torch.randn(1, 1, 8192, device="cuda", dtype=torch.bfloat16)
    expected = layer(x)
    with (
        gb10.optimize(layer, graphs=True),
        patch.object(gb10.gates, "_combine", wraps=gb10.gates._combine) as calls,
    ):
        first = layer(hyper_input=x)
        layer(-x)
        assert calls.call_count == 0
        for u, v in zip(expected, first, strict=True):
            same(u, v)
        assert first[1] is x
        first[0].zero_()
        same(layer(x)[0], expected[0])
        with layer.hc_norm.register_forward_hook(lambda *args: None):
            same(layer(x)[0], expected[0])
            assert calls.call_count == 1
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            same(layer(x)[0], expected[0])
        torch.cuda.current_stream().wait_stream(other)
        assert calls.call_count == 2
        layer.input_mix_weight_up.weight = torch.nn.Parameter(
            layer.input_mix_weight_up.weight.clone()
        )
        same(layer(x)[0], expected[0])
        assert calls.call_count == 3


@torch.inference_mode()
def test_tensor_core_checks_and_routing(gb10, same):
    api = gb10.experts
    assert api._backend()
    device = torch.device("cuda", torch.cuda.current_device())
    assert api.qualified("experts", device)
    ids = torch.tensor([7, 0, 3, 4, 2, 6, 5, 1], device=device)
    for msize, k in ((1024, 2048), (2048, 512)):
        w = torch.empty((8, msize, k), device=device, dtype=torch.bfloat16)
        x = torch.empty((1 if k == 2048 else 8, k), device=device, dtype=w.dtype)
        for case in ("normal", "zero", "tiny", "raw"):
            w.normal_()
            x.normal_()
            if case == "zero":
                w.fill_(-0.0)
            if case == "tiny":
                x.mul_(1.0e-37)
            if case == "raw":
                for tensor in (x, w):
                    tensor.view(torch.int16).random_(-32768, 32768)
            y = torch.bmm(w[ids], x.expand(8, k).contiguous()[..., None]).squeeze(-1)
            same(api._project(x, w, ids), y)


@torch.inference_mode()
def test_experts_only_qualified_batched_mm(gb10, same):
    cfg = m.Qwen4MoeTextConfig(num_experts=256, num_experts_per_tok=8)
    cfg._experts_implementation = "batched_mm"
    with torch.device("meta"):
        block = m.Qwen4MoeTextSparseMoeBlock(cfg).bfloat16().eval()
    block.to_empty(device="cuda")
    for p in block.parameters():
        p.normal_(std=0.02)
    for tokens in (1, 2, 3, 4, 5, 8, 9):
        fast = tokens in (1, 2, 3, 4, 8)
        if fast:
            assert gb10.experts.qualified(
                "experts", block.experts.down_proj.device, tokens
            )
        x = torch.randn(1, tokens, 2048, device="cuda", dtype=torch.bfloat16)
        expected = block(x)
        with (
            gb10.optimize(block),
            patch.object(gb10.experts, "_project", wraps=gb10.experts._project) as mock,
        ):
            same(expected, block(x))
            assert mock.call_count == (2 if fast else 0)
        if tokens == 1:
            with gb10.optimize(block, graphs=True):
                same(expected, block(hidden_states=x))
    cfg._experts_implementation = "grouped_mm"
    x = torch.randn(4, 1, 2048, device="cuda", dtype=torch.bfloat16)
    expected = block(x)
    with (
        gb10.optimize(block),
        patch.object(gb10.experts, "_project", side_effect=AssertionError),
    ):
        same(expected, block(x))


@pytest.mark.parametrize("kind", ["linear", "indexed"])
@pytest.mark.parametrize("batch", [1, 3, 8])
@torch.inference_mode()
def test_each_attention_feature_subset(gb10, same, kind, batch):
    """Ablations are public API. Compare both outputs and the next call's state."""
    from itertools import combinations

    from transformers.cache_utils import DynamicCache

    cfg = m.Qwen4MoeTextConfig(
        indexer_head_dim=128,
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1e7,
        },
    )
    cfg._attn_implementation = "sdpa"
    linear = kind == "linear"
    features = (
        ("conv", "prefill", "recurrent") if linear else ("rope", "qsa", "sdpa", "gates")
    )
    with torch.device("meta"):
        layer = (
            (
                m.Qwen4MoeTextGatedDeltaNet(cfg, layer_idx=0)
                if linear
                else m.Qwen4MoeTextAttention(cfg, layer_idx=3)
            )
            .bfloat16()
            .eval()
        )
    layer.to_empty(device="cuda")
    for parameter in layer.parameters():
        parameter.normal_(std=0.02)
    inputs = []
    offset = 0
    for n in (65, 1, 1, 5):
        offset += n
        hidden = torch.randn(batch, n, 2048, device="cuda", dtype=torch.bfloat16)
        cos, sin = torch.randn(2, 1, n, 64, device="cuda", dtype=hidden.dtype)
        mask = (
            torch.arange(offset + 1, device="cuda")
            - torch.arange(batch, device="cuda")[:, None]
            - 2
        ).clamp_min(0)
        inputs.append((hidden, (cos, sin), mask))

    def run():
        result = []
        cache = DynamicCache(config=cfg)
        for x, angles, mask in inputs:
            if linear:
                values = (
                    layer(x, cache=cache),
                    cache.get_conv_state(0),
                    cache.get_recurrent_state(0),
                    cache.layers[0].cumulative_length_linear,
                )
            else:
                out = layer(x, angles, mask, cache=cache)[0]
                kv = cache.layers[3]
                values = (
                    out,
                    kv.keys,
                    kv.values,
                    kv.compressed_states["indexer"],
                    cache.get_compression_tail(3),
                )
            result.extend(value.clone() for value in values)
        return result

    reference = run()
    obj, method, feature = (
        (gb10.delta, "_recurrent", "recurrent")
        if linear
        else (gb10.sdpa, "_decode", "sdpa")
    )
    if not linear:
        assert gb10.sdpa.qualified("sdpa", hidden.device, batch)
    for size in range(1, len(features) + 1):
        for subset in combinations(features, size):
            with (
                gb10.optimize(layer, subset),
                patch.object(obj, method, wraps=getattr(obj, method)) as probe,
            ):
                actual = run()
                assert probe.call_count == (2 if feature in subset else 0)
            for before, after in zip(reference, actual, strict=True):
                same(before, after)


@torch.inference_mode()
def test_batch_adapter_guard(gb10):
    x = torch.zeros(4, 1, 2048, device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(50, device=x.device).repeat(4, 1)
    angles = tuple(torch.randn(2, 4, 1, 64, device=x.device, dtype=x.dtype))
    args = (x, angles, mask, None, {})
    assert gb10._eligible(*args)
    for index, bad in [
        (0, x.expand(4, 2, 2048)),
        (0, x.expand(4, 2049, 2048)),
        (1, angles[:1]),
        (2, mask[:1]),
        (2, mask.float()),
        (3, object()),
        (4, {"seq_idx": x}),
        (4, {"cu_seqlens": mask}),
    ]:
        altered = list(args)
        altered[index] = bad
        assert not gb10._eligible(*altered)


@pytest.mark.parametrize("batch", [3, 4, 8])
@torch.inference_mode()
def test_shared_expert_slots(gb10, same, batch):
    """The same expert can cross a 16-slot tile boundary or fill the entire tile."""
    api = gb10.experts
    d = torch.device("cuda", torch.cuda.current_device())
    patterns = (
        torch.arange(batch * 8, device=d),
        torch.zeros(batch * 8, device=d, dtype=torch.int64),
        torch.arange(batch * 8, device=d).remainder(3),
        torch.randint(0, 19, (batch * 8,), device=d),
    )
    for msize, k in ((1024, 2048), (2048, 512)):
        w = torch.randn((batch * 8, msize, k), device=d, dtype=torch.bfloat16)
        x = torch.randn(batch if k == 2048 else batch * 8, k, device=d, dtype=w.dtype)
        for edge in (False, True):
            if edge:
                x.view(torch.int16).random_(-32768, 32768)
                w[0].fill_(-0.0)
            expanded = x.repeat_interleave(8, 0) if k == 2048 else x
            for ids in patterns:
                route = api._route(ids)
                y = torch.bmm(w[ids], expanded[..., None]).squeeze(-1)
                same(y, api._project(x, w, ids, route))
