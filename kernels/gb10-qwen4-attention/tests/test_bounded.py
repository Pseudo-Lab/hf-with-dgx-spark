"""Validate device-length attention and the no-pruning mask against stock Qwen4."""

import random

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


@torch.inference_mode()
def test_live_length(kernel, gb10, same):
    # Use a single capture at every length. Poison unused capacity so a stale
    # value or a spurious final padding tile cannot silently pass.
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    k = torch.empty((1, 2, 2048, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    q = torch.randn((1, 16, 1, 256), device="cuda", dtype=k.dtype)
    k.normal_()
    v.normal_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            kernel.bounded._attention(q, k, v, pos)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = kernel.bounded._attention(q, k, v, pos)
    for n in [
        2048,
        2047,
        1025,
        1024,
        847,
        512,
        385,
        384,
        383,
        257,
        256,
        255,
        129,
        128,
        127,
        64,
        17,
        4,
        2,
        1,
    ]:
        k[:, :, n:] = float("nan")
        v[:, :, n:] = float("nan")
        pos.fill_(n - 1)
        graph.replay()
        mask = torch.ones((1, 1, 1, n), device=q.device, dtype=torch.bool)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.view(1, 2, 8, 256),
            k[:, :, :n].contiguous(),
            v[:, :, :n].contiguous(),
            mask,
            scale=0.0625,
        ).reshape_as(y)
        same(y, expected)


@pytest.mark.parametrize("batch", [1, 2, 3, 8])
@torch.inference_mode()
def test_unpruned(gb10, same, batch):
    cfg = m.Qwen4MoeTextConfig()
    cfg._attn_implementation = "sdpa"
    rng = random.Random(334)
    for n in (1, 2, 3, 4, 5, 13, 49, 240, 512, 2047, 2048, 2051):
        for queries in sorted({1, min(2, n), min(n, 10), min(n, 49), n}):
            if queries * batch > 8192:
                continue
            for kind in range(7):
                seq = torch.ones((batch, n), dtype=torch.long, device="cuda")
                if kind in (2, 3, 4, 6):
                    seq.random_(0, 2)
                if kind in (4, 5, 6):
                    seq[:, ::7] += 3
                prefix = rng.choice([0, -1, -3, -7]) if kind == 6 else 0
                counts = torch.nn.functional.pad(seq.cumsum(-1), (1, 0)) + prefix
                width = min(512, rng.choice([1, (n + 3) // 4, n // 4 + 1, 512]))
                scores = torch.randn((batch, queries, width), device="cuda").relu()
                scores[:, :, ::17] = float("nan")
                indices = m.select_compression_indices(scores, counts, 2048, 4)
                same(gb10.qsa._select(scores, counts), indices)
                # Some deliberately discontinuous masks yield ranks outside
                # [0,n). Compare their indices, and use the bounded scatter.
                ref = gb10.qsa._selection_mask(indices, n)
                same(gb10.qsa._unpruned(counts, queries, width), ref)
                if kind <= 3:
                    same(ref, m.build_attention_mask_from_topk(cfg, indices, None, n))
    with pytest.raises(ValueError):
        gb10.qsa._unpruned(counts, queries, 513)
