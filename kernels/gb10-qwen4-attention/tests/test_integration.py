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
def test_experts_only_one_token(gb10, same):
    cfg = m.Qwen4MoeTextConfig(num_experts=256, num_experts_per_tok=8)
    cfg._experts_implementation = "batched_mm"
    with torch.device("meta"):
        block = m.Qwen4MoeTextSparseMoeBlock(cfg).bfloat16().eval()
    block.to_empty(device="cuda")
    for p in block.parameters():
        p.normal_(std=0.02)
    for tokens in [1, 2]:
        x = torch.randn(1, tokens, 2048, device="cuda", dtype=torch.bfloat16)
        expected = block(x)
        with (
            gb10.optimize(block),
            patch.object(gb10.experts, "_project", wraps=gb10.experts._project) as mock,
        ):
            same(expected, block(x))
            assert mock.call_count == (2 if tokens == 1 else 0)
        if tokens == 1:
            with gb10.optimize(block, graphs=True):
                same(expected, block(hidden_states=x))
