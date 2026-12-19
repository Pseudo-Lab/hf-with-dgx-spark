"""Tiled CUDA Rust QSA scores, tie membership, dispatch and cache equivalence."""

import pytest
import torch


def inputs(n):
    w = (n + 3) // 4
    q = torch.randn((1, n, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, w, 128), device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(n + 1, device="cuda")[None, :]
    return q, k, mask


@pytest.mark.parametrize(
    "n",
    [
        2049,
        2051,
        2052,
        2175,
        2176,
        2177,
        2489,
        3072,
        3969,
        4096,
        4097,
        5117,
        7653,
        8191,
        8192,
        8193,
        16129,
        16384,
        16385,
        24576,
        32641,
        32768,
    ],
)
@torch.inference_mode()
def test_triangle(gb10, same, n):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        select_compression_indices,
    )

    tri = gb10.triangle
    q, k, mask = inputs(n)
    # Repeated groups, exact zeros, unbalanced partial sums, cancellation.
    q[:, ::19] = -0.0
    q[:, 2::11, :, 1::2] = -q[:, 2::11, :, ::2]
    k[:, 32:128] = k[:, :32].repeat(1, 3, 1)
    q[:, 5::11] *= 2**22
    k[:, 5::19] *= 2**-21
    w = k.size(1)
    # Compare the FP32 bit patterns even if a small error would not
    # change membership. Never read the omitted causal tiles.
    packed = tri._prepare(q, k, mask)
    a, b = packed
    same(
        a[:, : 4 * n].reshape(16, 8, n, 4),
        q.view(n, 4, 8, 16).permute(3, 2, 0, 1).float(),
    )
    same(b[:, :w].reshape(16, 8, w), k.view(w, 8, 16).permute(2, 1, 0).float())
    fns = gb10.membership._loaded(q.device)
    fused = tri._score(fns, packed)
    ref = (q.float() @ k.transpose(-1, -2).float().unsqueeze(1)).relu().sum(
        -2
    ) / 128**0.5
    for start in range(2048, n, 512):
        end = min(n, start + 512)
        valid = torch.arange(w, device=q.device)[None, :] < (
            (torch.arange(start, end, device=q.device)[:, None] + 1) // 4
        )
        same(fused[start:end, :w][valid], ref[0, start:end][valid])
    gold = select_compression_indices(ref, mask, 2048, 4)
    selected = tri.select(q, k, mask)
    assert isinstance(selected, gb10.membership.Membership)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        length = min(end + 128, n)
        same(
            selected.expand(start, end, length),
            gb10.qsa._selection_mask(gold[:, start:end], length),
        )


@torch.inference_mode()
def test_decline(gb10, monkeypatch):
    tri = gb10.triangle
    q, k, mask = inputs(2219)
    assert tri.select(q, k, mask) is not None
    for invalid in [q.float(), q[:, 1:], q.view(1, -1, 128), torch._neg_view(q)]:
        assert tri.select(invalid, k, mask) is None
    assert tri.select(q, k[:, :-1], mask) is None
    for m in (
        mask.int(),
        mask + 1,
        (mask - 13).clamp_min(0),
        mask + (mask > 2049).long(),
    ):
        assert tri.select(q, k, m) is None
    for x in (q, k):
        save = x.flatten()[-1].item()
        for v in (torch.inf, -torch.inf, torch.nan, 2**49, -(2**-49), 1e-39):
            x.flatten()[-1] = v
            assert tri.select(q, k, mask) is None
        x.flatten()[-1] = save
    with monkeypatch.context() as patch:
        patch.setattr(tri, "_version", lambda: False)
        assert tri.select(q, k, mask) is None
    with monkeypatch.context() as patch:
        patch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
        assert tri.select(q, k, mask) is None
    with monkeypatch.context() as patch:
        patch.setattr(tri.membership, "_loaded", lambda _: None)
        assert tri.select(q, k, mask) is None


@pytest.mark.parametrize(
    "n,pad", [(2049, 0), (2177, 7), (3073, 0), (4096, 0), (4097, 0), (8193, 0)]
)
@torch.inference_mode()
def test_indexed_layer(gb10, same, n, pad):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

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
    with torch.device("meta"):
        layer = m.Qwen4MoeTextAttention(cfg, 3).bfloat16().eval()
    layer.to_empty(device="cuda")
    for p in layer.parameters():
        p.normal_(std=0.02)
    hidden = torch.randn(1, n, 2048, device="cuda", dtype=torch.bfloat16)
    a, b = torch.randn(2, 1, n, 64, device="cuda", dtype=hidden.dtype)
    mask = (torch.arange(n + 1, device="cuda")[None, :] - pad).clamp_min(0)

    def run():
        cache = DynamicCache(config=cfg)
        y = layer(hidden, (a, b), mask, cache=cache)[0]
        kv = cache.layers[3]
        return (
            y,
            kv.keys,
            kv.values,
            kv.compressed_states["indexer"],
            cache.get_compression_tail(3),
        )

    gold = run()
    direct = layer.indexer(hidden, (a, b), mask)
    with gb10.optimize(layer, {"qsa", "sdpa", "rope", "gates"}):
        with gb10._prefix_calls() as used:
            out = run()
        assert used == ["ordered" if pad else "triangle"]
        with gb10._prefix_calls(ordered=True) as base:
            old = run()
        assert base == ["ordered"]
        with gb10._prefix_calls() as ordered:
            same(layer.indexer(hidden, (a, b), mask), direct)
        assert ordered == ["ordered"]
    for new, expected, prior in zip(out, gold, old, strict=True):
        same(new, expected)
        same(prior, expected)
