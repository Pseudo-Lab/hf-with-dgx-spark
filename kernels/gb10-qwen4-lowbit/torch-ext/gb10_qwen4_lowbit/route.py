"""Eight-way expert selection for a single row of 256 softmax probabilities.

Keep PyTorch's FP32 softmax. Match this CUDA backend's unstable top-k
permutation, including ties. Changing the order changes the weighted sum.
"""

from functools import cache

import torch
import triton
import triton.language as tl

from .checks import supported


@triton.jit
def _select(P, Weights, Ids):
    b = tl.program_id(0)
    i = tl.arange(0, 256)
    p = tl.load(P + b * 256 + i)
    key = tl.where(p != p, float("inf"), p)  # noqa: PLR0124 - device NaN check
    cutoff = tl.min(tl.topk(key, 8), 0)
    # Gather strictly larger elements in original index order, then fill
    # unoccupied slots with the first occurrences of the boundary value.
    rank = tl.where(key > cutoff, 512 - i, tl.where(key == cutoff, 256 - i, 0))
    ids = (512 - tl.topk(rank, 8)) & 255
    lane = tl.arange(0, 8)
    score = tl.load(P + b * 256 + ids)
    value = tl.where(score != score, float("inf"), score)  # noqa: PLR0124 - device NaN check
    # torch 5c488690 TensorTopK.cu and SortUtils.cuh use the 32-entry
    # bitonic sort even at k=8. Padding does not move real entries, but
    # the extra two descending merges still permute equal keys.
    for stage in tl.static_range(1, 6):
        for j in tl.static_range(min(stage, 3)):
            stride = 1 << (min(stage, 3) - 1 - j)
            reverse = (lane & (1 << stage)) != 0
            right = (lane & stride) != 0
            peer = tl.gather(value, lane ^ stride, axis=0)
            partner = tl.gather(ids, lane ^ stride, axis=0)
            swap = tl.where(right, peer > value, value > peer) == reverse
            value = tl.where(swap, peer, value)
            ids = tl.where(swap, partner, ids)
    chosen = tl.load(P + b * 256 + ids)
    tl.store(Ids + b * 8 + lane, ids)
    tl.store(Weights + b * 8 + lane, tl.div_rn(chosen, tl.sum(chosen, 0)))


def select(p):
    shape = (p.size(0), 8)
    weights = torch.empty(shape, device=p.device, dtype=torch.bfloat16)
    ids = torch.empty(shape, device=p.device, dtype=torch.int64)
    _select[(p.size(0),)](p, weights, ids, num_warps=1, enable_fp_fusion=False)
    return weights, ids


def compare(probs):
    w, ids = select(probs)
    ref, indices = probs.topk(8, dim=-1)
    ref = (ref / ref.sum(-1, keepdim=True)).bfloat16()
    if not torch.equal(ids, indices) or not torch.equal(
        w.view(torch.int16), ref.view(torch.int16)
    ):
        raise RuntimeError("The installed top-k or normalization order differs")


@cache
@torch.inference_mode()
def qualify(device):
    if not supported(device):
        raise RuntimeError("Use the pinned GB10 stack for the router")
    rng = torch.Generator(device=device).manual_seed(131)
    x = torch.randn(1536, 256, device=device, generator=rng)
    x[0].zero_()
    x[1].fill_(float("nan"))
    x[2:512].round_()
    x[512:1024] *= 16.0
    p = x.bfloat16().float().softmax(-1)
    compare(p)
    for i in range(0, 1536, 127):
        compare(p[i : i + 1])
    return True


def forward(original, hidden_states):
    layer = original.__self__
    x = hidden_states
    if (
        x.numel() != 2048
        or x.size(-1) != 2048
        or not x.is_contiguous()
        or x.is_neg()
        or x.dtype != torch.bfloat16
        or layer.training
        or not supported(x.device)
    ):
        return original(x)
    logits = torch.nn.functional.linear(x.reshape(1, 2048), layer.weight)
    p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    weights, ids = select(p)
    return logits, weights, ids


def install(layers, stack, attention):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextTopKRouter

    qualify(layers[0].mlp.gate.weight.device)
    for block in layers:
        layer = block.mlp.gate
        if not (
            type(layer) is Qwen4MoeTextTopKRouter
            and "forward" not in vars(layer)
            and layer.norm_topk_prob
            and (layer.hidden_dim, layer.top_k, layer.num_experts) == (2048, 8, 256)
            and layer.weight.shape == (256, 2048)
            and layer.weight.dtype == torch.bfloat16
        ):
            raise ValueError("Expected the Qwen4 top-8 router")
        stack.enter_context(attention.integration._replace(layer, forward))
