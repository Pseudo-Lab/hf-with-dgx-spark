import torch
import triton
import triton.language as tl


@triton.jit
def _gated_rms(X, G, W, Y, rows, eps, BLOCK_M: tl.constexpr):
    # One warp reduces a full 128-channel value head.
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, 128)
    idx = row[:, None] * 128 + col[None, :]
    valid = row[:, None] < rows
    x = tl.load(X + idx, mask=valid, other=0.0).to(tl.float32)
    gate = tl.load(G + idx, mask=valid, other=0.0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 128) + eps)
    # Match both rounding points of the Transformers eager forward.
    norm = (x * inv[:, None]).to(X.dtype.element_ty)
    weighted = (norm.to(tl.float32) * w[None, :]).to(X.dtype.element_ty)
    tl.store(Y + idx, weighted.to(tl.float32) * tl.sigmoid(gate), mask=valid)


def rms_norm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> torch.Tensor:
    """Normalize the last dimension, scale, then apply a per-element output gate."""
    x = hidden_states
    if not x.ndim or x.shape != gate.shape or weight.shape != (x.shape[-1],):
        raise ValueError(
            "Expected x and gate of shape (..., D) and weight of shape (D,)"
        )
    if not (x.device == gate.device == weight.device):
        raise ValueError("All inputs must be on the same device")
    if activation not in ("sigmoid", "silu"):
        raise ValueError(f"Unsupported activation: {activation}")

    if (
        x.is_cuda
        and x.shape[-1] == 128
        and 0 < x.numel() < 2**31
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == gate.dtype == weight.dtype
        and activation == "sigmoid"
        and x.is_contiguous()
        and gate.is_contiguous()
        and weight.is_contiguous()
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or gate.requires_grad or weight.requires_grad)
        )
    ):
        rows = x.numel() // 128
        block = 1 if rows < 256 else 8
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _gated_rms[(triton.cdiv(rows, block),)](
                x, gate, weight, y, rows, eps, BLOCK_M=block, num_warps=block
            )
        return y

    xf = x.float()
    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    act = torch.sigmoid if activation == "sigmoid" else torch.nn.functional.silu
    return (weight * norm.to(x.dtype) * act(gate.float())).to(x.dtype)
