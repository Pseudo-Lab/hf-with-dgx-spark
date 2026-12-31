"""Direct expert reads for the two pinned BF16 batched GEMMs."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl

from .checks import qualified
from .runtime import BATCHES, supported, tensor


@triton.jit
def _indexed_mm(X, W, Ids, Out, M: tl.constexpr, K: tl.constexpr):
    # One warp owns sixteen output channels. The original cuBLAS kernels
    # for these two shapes use BF16 tensor ops with a 16-wide K dimension.
    # Preserve their K order and FP32 accumulator across 128-wide tiles.
    h = tl.program_id(1)
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    expert = tl.load(Ids + h)
    valid = (expert >= 0) & (expert < 256)
    w = W + expert * M * K
    x = X + (h // 8) * K if K == 2048 else X + h * K
    acc = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(K // 128):
        col = tile * 128 + tl.arange(0, 128)
        matrix = tl.load(w + rows[:, None] * K + col[None, :], mask=valid, other=0.0)
        v = tl.load(x + col)
        acc = tl.dot(
            matrix, tl.broadcast_to(v[:, None], (128, 16)), acc, out_dtype=tl.float32
        )
    # Only one of the identical columns is needed.
    n = tl.arange(0, 16)
    tl.store(Out + h * M + rows[:, None] + n[None, :], acc, mask=n[None, :] == 0)


@triton.jit
def _grouped_mm(X, W, Sorted, Positions, Out, M: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    first = tl.program_id(1)
    total = tl.num_programs(1)
    expert = tl.load(Sorted + first)
    prev = tl.load(Sorted + first - 1, mask=first > 0, other=-1)
    # Only the first slot per expert computes a tile. Split long runs at
    # multiples of 16 to keep at most 16 output columns in a warp.
    if (first % 16 != 0) & (expert == prev):
        return
    valid = (expert >= 0) & (expert < 256)
    w = W + expert * M * K
    item = first + tl.arange(0, 16)
    allowed = (item < total) & (item // 16 == first // 16)
    choose = tl.load(Sorted + item, mask=allowed, other=-1)
    live = allowed & (choose == expert)
    slot = tl.load(Positions + item, mask=live, other=0).to(tl.int32)
    src = slot // 8 if K == 2048 else slot
    acc = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(K // 128):
        col = tile * 128 + tl.arange(0, 128)
        matrix = tl.load(w + row[:, None] * K + col[None, :], mask=valid, other=0.0)
        v = tl.load(X + src[:, None] * K + col[None, :], mask=live[:, None], other=0.0)
        acc = tl.dot(matrix, tl.trans(v), acc, out_dtype=tl.float32)
    # Store in the original top-k order before gating and summation.
    tl.store(Out + slot[None, :] * M + row[:, None], acc, mask=live[None, :])


def _route(ids):
    # Compute the permutation once per layer for both projections.
    return ids.flatten().sort()


def _project(x, weight, ids, route=None):
    _, m, k = weight.shape
    y = torch.empty((ids.numel(), m), dtype=x.dtype, device=x.device)
    grid = (m // 16, ids.numel())
    if route is None:
        _indexed_mm[grid](x, weight, ids, y, m, k, num_warps=1, num_stages=3)
    else:
        labels, positions = route
        _grouped_mm[grid](
            x, weight, labels, positions, y, m, k, num_warps=1, num_stages=3
        )
    return y


@lru_cache(maxsize=1)
def _installed():
    try:
        return version("nvidia-cublas") == "13.1.1.3"
    except PackageNotFoundError:
        return False


def _backend():
    return (
        _installed()
        and torch.backends.cuda.preferred_blas_library() == torch._C._BlasBackend.Cublas
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.are_deterministic_algorithms_enabled()
    )


def experts(original, hidden_states, top_k_index, top_k_weights):
    from transformers.integrations.moe import get_best_experts_implementation

    layer = original.__self__
    x = hidden_states
    ids = top_k_index
    device = x.device
    impl = layer.config._experts_implementation
    if (
        x.ndim == 2
        and x.size(0) in BATCHES
        and x.size(1) == 2048
        and not layer.training
        and supported(x)
        and _backend()
        and tensor(x, device, torch.bfloat16, (x.size(0), 2048))
        and tensor(ids, device, torch.int64, (x.size(0), 8))
        and tensor(top_k_weights, device, x.dtype, (x.size(0), 8))
        and layer.has_gate
        and not layer.has_bias
        and not layer._is_expert_parallel
        and not layer.is_transposed
        and not layer.has_post_expert_norm
        and tensor(layer.gate_up_proj, device, x.dtype, (256, 1024, 2048))
        and tensor(layer.down_proj, device, x.dtype, (256, 2048, 512))
        and (
            impl == "batched_mm"
            or (
                impl == "auto"
                and get_best_experts_implementation(layer, x, ids) == "batched_mm"
            )
        )
        and qualified("experts", device, x.size(0))
    ):
        route = _route(ids) if x.size(0) >= 3 else None
        up = _project(x, layer.gate_up_proj, ids, route)
        middle = layer._apply_gate(up)
        if not tensor(middle, device, x.dtype, (x.size(0) * 8, 512)):
            return original(hidden_states, top_k_index, top_k_weights)
        down = _project(middle, layer.down_proj, ids, route)
        return (down.view(-1, 8, 2048) * top_k_weights.unsqueeze(-1)).sum(1)
    return original(hidden_states, top_k_index, top_k_weights)
