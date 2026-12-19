from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from kernels import get_local_kernel
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated


@pytest.fixture(scope="module")
def kernel():
    assert torch.cuda.get_device_capability() == (12, 1)
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


def same_bits(a, b):
    assert a.dtype == b.dtype
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 32, 255, 256, 257, 1568, 27104])
@torch.inference_mode()
def test_ordered_forward(kernel, dtype, rows):
    torch.manual_seed(42)
    x = torch.randn((rows, 128), device="cuda", dtype=dtype) * 0.002
    gate = torch.randn_like(x) * 0.2
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(x)
    layer.weight.normal_()
    expected = layer(x, gate)
    jit = kernel.exact._exact_rms
    with patch.object(jit, "run", wraps=jit.run) as launch:
        with patch.object(
            kernel.exact, "_reference", side_effect=AssertionError("Reference used")
        ):
            raw = kernel.rms_norm_gated_exact(x, gate, layer.weight, checked=False)
        checked = kernel.rms_norm_gated_exact(x, gate, layer.weight)
    assert launch.call_count == 2
    same_bits(raw, expected)
    same_bits(checked, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_all_finite_gate_patterns(kernel, dtype):
    g = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(dtype)
    g = g.masked_fill(~g.isfinite(), 0).reshape(-1, 128)
    torch.manual_seed(42)
    x = torch.randn_like(g)
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(x)
    layer.weight.normal_()
    same_bits(
        kernel.rms_norm_gated_exact(x, g, layer.weight, checked=False), layer(x, g)
    )


@torch.inference_mode()
def test_sigmoid_rounding_boundary(kernel):
    # Recorded weighted value at the first short-prompt discrepancy.
    x = torch.ones((32, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.full_like(x[0], 0.12060546875)
    g = torch.full_like(x, 0.01214599609375)
    expected = torch.full_like(x, 0.060791015625)
    same_bits(kernel.rms_norm_gated_exact(x, g, w, checked=False), expected)
    assert not torch.equal(kernel.rms_norm_gated(x, g, w), expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_checked_exceptional_inputs(kernel, dtype):
    x = torch.ones((32, 128), device="cuda", dtype=dtype)
    x[0, :] = 0
    x[1, 0] = float("inf")
    x[2, 0] = float("nan")
    x[3, 1] = -0.0
    gate = torch.zeros_like(x)
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(x)
    same_bits(kernel.rms_norm_gated_exact(x, gate, layer.weight), layer(x, gate))


def test_check_repairs_injected_bit_errors(kernel):
    ref = torch.tensor([0, -32768, 32705, 16256], device="cuda", dtype=torch.int16)
    candidate = ref.clone()
    candidate[1] = 0
    candidate[2] ^= 1
    candidate[3] ^= 1
    result = kernel.exact._checked(
        candidate.view(torch.bfloat16), ref.view(torch.bfloat16)
    )
    same_bits(result, ref.view(torch.bfloat16))


@pytest.mark.parametrize(
    "case", ["unaligned", "silu", "strided", "fp32", "width", "empty"]
)
@torch.inference_mode()
def test_no_launch_outside_contract(kernel, case):
    x = torch.randn(33, 128, device="cuda", dtype=torch.bfloat16)
    if case == "unaligned":
        x = x.flatten()[1:4097].view(32, 128)
        assert x.is_contiguous() and x.data_ptr() % 16
    if case == "strided":
        x = x[::2]
    if case == "fp32":
        x = x.float()
    if case == "width":
        x = x[:, :64].contiguous()
    if case == "empty":
        x = x[:0]
    gate = torch.randn_like(x)
    layer = Qwen4MoeTextRMSNormGated(
        x.shape[-1], activation="silu" if case == "silu" else "sigmoid"
    ).to(x)
    with patch.object(
        kernel.exact._exact_rms, "run", side_effect=AssertionError("Unexpected launch")
    ):
        actual = kernel.rms_norm_gated_exact(
            x, gate, layer.weight, activation=layer.activation
        )
    torch.testing.assert_close(actual, layer(x, gate), rtol=0, atol=0)


def test_training_uses_autograd(kernel):
    x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    w = torch.ones_like(x[0], requires_grad=True)
    kernel.rms_norm_gated_exact(x, g, w).sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in (x, g, w))
