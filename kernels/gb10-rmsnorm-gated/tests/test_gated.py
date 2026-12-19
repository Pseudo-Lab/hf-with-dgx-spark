from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated


@pytest.fixture(scope="session")
def kernel():
    if not torch.cuda.is_available():
        pytest.fail("Run the GB10 validation suite on a CUDA device")
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 32, 255, 256, 257, 8192, 32768])
@torch.inference_mode()
def test_qwen4(kernel, rows, dtype):
    torch.manual_seed(42)
    x = torch.randn(rows, 128, device="cuda", dtype=dtype)
    x[0].zero_()
    gate = torch.randn_like(x) * 4
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(x)
    layer.weight.normal_()
    actual = kernel.rms_norm_gated(x, gate, layer.weight)
    tol = 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual, layer(x, gate), rtol=tol, atol=1e-5)


@pytest.mark.parametrize("case", ["empty", "strided", "fp32", "width", "silu", "mixed"])
@torch.inference_mode()
def test_fallback(kernel, case):
    torch.manual_seed(7)
    width = 96 if case == "width" else 128
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    activation = "silu" if case == "silu" else "sigmoid"
    x = torch.randn(2, 8, width, dtype=dtype, device="cuda")
    if case == "strided":
        x = x.transpose(0, 1)
    if case == "empty":
        x = x[:0]
    gate = torch.randn_like(x)
    layer = Qwen4MoeTextRMSNormGated(width, eps=1e-5, activation=activation).to(x)
    if case == "mixed":
        layer.float()
    actual = kernel.layers.RMSNormGated.forward(layer, x, gate)
    torch.testing.assert_close(actual, layer(x, gate), rtol=0, atol=0)


def test_gradients(kernel):
    x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    w = torch.ones_like(x[0], requires_grad=True)
    y = kernel.rms_norm_gated(x, g, w)
    y.sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in (x, g, w))


def test_contract(kernel):
    x = torch.ones((2, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        kernel.rms_norm_gated(x, x[0], x[0])
    with pytest.raises(ValueError, match="shape"):
        kernel.rms_norm_gated(x, x, x)
    with pytest.raises(ValueError, match="device"):
        kernel.rms_norm_gated(x, x, x[0].cpu())
    with pytest.raises(ValueError, match="activation"):
        kernel.rms_norm_gated(x, x, x[0], activation="tanh")
