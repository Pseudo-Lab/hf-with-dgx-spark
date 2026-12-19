from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from kernels import get_local_kernel
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated


@pytest.fixture(scope="module")
def api():
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build").single


def same(a, b):
    assert a.dtype == b.dtype
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def inputs(rows=32):
    x = torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda") * 0.002
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(x)
    layer.weight.data.normal_()
    return x, torch.randn_like(x), layer


@torch.inference_mode()
def test_once_per_device_not_per_shape_or_stream(api):
    with (
        patch.object(api, "_plans", {}),
        patch.object(api, "_reference", wraps=api._reference) as ref,
        patch.object(api, "_launch", wraps=api._launch) as launch,
    ):
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for i, n in enumerate([32, 32, 1, 33, 257, 1568, 27104]):
            with torch.cuda.stream(streams[i % 2]):
                x, g, layer = inputs(n)
                actual = api.rms_norm_gated_gb10(x, g, layer.weight)
                same(actual, layer(x, g))
        assert ref.call_count == 1
        assert ref.call_args.args[0].shape == (512, 128)
        assert launch.call_count == 7
        table = api._plans[x.device][1]
        assert table.numel() == 65536 and table.dtype == torch.float32


@pytest.mark.parametrize("target", ["x", "gate", "weight"])
@torch.inference_mode()
def test_every_bf16_encoding(api, target):
    x, g, layer = inputs(512)
    values = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(x.dtype)
    if target == "gate":
        g.copy_(values.view_as(g))
    if target == "x":
        x.copy_(values.view_as(x))
    assert api._plan(x.device) is not None
    with patch.object(api, "_reference", side_effect=AssertionError("Eager used")):
        for weight in values.view_as(x) if target == "weight" else [layer.weight]:
            if target == "weight":
                layer.weight.copy_(weight)
            same(api.rms_norm_gated_gb10(x, g, layer.weight), layer(x, g))


@torch.inference_mode()
def test_replay_rounding_boundary(api):
    x, g, layer = inputs()
    x.fill_(1)
    g.fill_(0.01214599609375)
    layer.weight.fill_(0.12060546875)
    same(
        api.rms_norm_gated_gb10(x, g, layer.weight), torch.full_like(x, 0.060791015625)
    )


@torch.inference_mode()
def test_bad_preflight_disables_kernel(api):
    x, g, layer = inputs()
    original = api._reference

    def corrupt_probe(*args):
        result = original(*args)
        if result.shape == (512, 128):
            result.view(torch.int16)[0, 0] ^= 1
        return result

    with (
        patch.object(api, "_plans", {}),
        patch.object(api, "_reference", side_effect=corrupt_probe) as ref,
        patch.object(api, "_launch", side_effect=AssertionError("Launched")),
    ):
        for _ in range(2):
            same(api.rms_norm_gated_gb10(x, g, layer.weight), layer(x, g))
        assert api._plans[x.device] is None
        assert ref.call_count == 3


@torch.inference_mode()
def test_unpinned_stack(api):
    x, g, layer = inputs()
    with (
        patch.object(api, "_plans", {}),
        patch.object(api.triton, "__version__", "different"),
        patch.object(api, "_single", None),
    ):
        same(api.rms_norm_gated_gb10(x, g, layer.weight), layer(x, g))
        assert api._plans[x.device] is None


@pytest.mark.parametrize(
    "case",
    [
        "eps",
        "silu",
        "strided",
        "unaligned",
        "fp16",
        "width",
        "neg",
        "empty",
        "autocast",
    ],
)
@torch.inference_mode()
def test_eager_once(api, case):
    x, g, layer = inputs()
    if case == "eps":
        layer.variance_epsilon = 1e-5
    elif case == "silu":
        layer.activation = "silu"
    elif case == "strided":
        x, g = x[::2], g[::2]
    elif case == "unaligned":
        g = g.flatten()[1:-127].view(-1, 128)
        x = x[:-1]
    elif case == "fp16":
        x, g, layer = x.half(), g.half(), layer.half()
    elif case == "width":
        x, g = x.reshape(-1, 64), g.reshape(-1, 64)
        layer = Qwen4MoeTextRMSNormGated(64, activation="sigmoid").to(x)
    elif case == "neg":
        g = torch._neg_view(g)
    elif case == "empty":
        x, g = x[:0], g[:0]
    with (
        torch.autocast("cuda", enabled=case == "autocast"),
        patch.object(api, "_plan", side_effect=AssertionError("Attempted fast path")),
        patch.object(api, "_reference", wraps=api._reference) as ref,
    ):
        actual = api.rms_norm_gated_gb10(
            x, g, layer.weight, layer.variance_epsilon, layer.activation
        )
        same(actual, layer(x, g))
        assert ref.call_count == 1


def test_backward(api):
    x, g, layer = inputs()
    x.requires_grad_()
    g.requires_grad_()
    with patch.object(api, "_plan", side_effect=AssertionError("Attempted fast path")):
        api.rms_norm_gated_gb10(x, g, layer.weight).sum().backward()
    assert all(v.grad is not None for v in (x, g, layer.weight))
