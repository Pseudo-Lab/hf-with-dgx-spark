"""The GB10 ranked index must match the pinned one-query FP32 result."""

from unittest.mock import patch

import pytest
import torch


def samples(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def reference(q, k):
    mat = k.transpose(-1, -2).float().unsqueeze(1)
    return torch.cat([row[None].float() @ mat for row in q]).view(len(q), 4, -1)


@pytest.mark.parametrize("w", (1024, 2048, 4096, 8192))
@torch.inference_mode()
def test_launch(kernel, gb10, same, w):
    mod = kernel.ranking
    q = samples(16, 1, 4, 128)
    k = samples(1, w, 128)
    for d in (*range(1, 9), 16):
        expected = reference(q[:d], k)
        with mod.observe(prior=True) as calls:
            same(mod.scores(q[:d], k), expected)
        assert not calls
        with (
            mod.observe() as calls,
            patch.object(mod, "_split", side_effect=AssertionError),
        ):
            same(mod.scores(q[:d], k), expected)
        assert calls == [(w, d)]


@pytest.mark.parametrize("d", (1, 2))
@torch.inference_mode()
def test_all_words(kernel, gb10, same, d):
    mod = kernel.ranking
    q = samples(d, 1, 4, 128).fill_(1)
    k = samples(1, 8192, 128).zero_()
    words = torch.arange(-32768, 32768, device=q.device, dtype=torch.int32).to(
        torch.int16
    )
    for i, part in enumerate(words.split(8192)):
        k.zero_()
        k[0, :, i * 16 + i * 2] = part.view(torch.bfloat16)
        same(mod._fast(q, k), reference(q, k))
    # Underflow, overflow, NaNs and cancellation, including signed zero.
    for scale in (-80, -66, -62, 60, 64, 88):
        q.normal_().mul_(2.0**scale)
        k.normal_().mul_(2.0**scale)
        same(mod._fast(q, k), reference(q, k))
    for _ in range(3):
        q.view(torch.int16).random_(-32768, 32768)
        k.view(torch.int16).random_(-32768, 32768)
        same(mod._fast(q, k), reference(q, k))


@pytest.mark.parametrize("w,d", ((1024, 1), (2048, 2), (4096, 4), (8192, 16)))
@torch.inference_mode()
def test_replay(kernel, gb10, same, w, d):
    mod = kernel.ranking
    q = samples(d, 1, 4, 128)
    k = samples(1, w, 128)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        assert mod._fast(q, k) is not None
    graph = torch.cuda.CUDAGraph()
    with mod.observe() as calls, torch.cuda.graph(graph, stream=side):
        output = mod.scores(q, k)
    assert calls == [(w, d)]
    for _ in range(3):
        q.normal_()
        k.normal_()
        graph.replay()
        same(output, reference(q, k))


@torch.inference_mode()
def test_guards(kernel, gb10, same, monkeypatch):
    mod = kernel.ranking
    q = samples(1, 1, 4, 128)
    k = samples(1, 1024, 128)
    # A contiguous one-word storage offset still breaks ld.global.v2.u32.
    for a, b in (
        (samples(q.numel() + 1)[1:].view_as(q), k),
        (q, samples(k.numel() + 1)[1:].view_as(k)),
    ):
        assert mod._fast(a, b) is None
        same(mod.scores(a, b), reference(a, b))
    for a, b in (
        (q.float(), k),
        (q, k[:, ::2]),
        (q, k[:, :777]),
        (q[:, 0], k),
        (q, k[0]),
        (q.repeat(9, 1, 1, 1), k),
        (q, k.float()),
    ):
        assert mod._fast(a, b) is None
    with patch.object(mod.triangle, "_version", return_value=False):
        assert mod._fast(q, k) is None
    with patch.object(mod, "qualified", return_value=False):
        assert mod._fast(q, k) is None
    with patch.object(torch, "get_float32_matmul_precision", return_value="high"):
        assert mod._fast(q, k) is None
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert mod._fast(q, k) is None
    with patch.object(mod.membership, "_loaded", return_value=None):
        assert mod._fast(q, k) is None
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    assert mod._fast(q, k) is None
