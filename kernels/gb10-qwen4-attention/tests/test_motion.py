"""Regressions for exact QSA sampling and persistent FP32 Gated DeltaNet scan."""

import math

import pytest
import torch


@pytest.mark.parametrize("n", [2049, 2051, 2177, 3073, 4096, 8191])
@torch.inference_mode()
def test_merge_four_heads_before_topk(gb10, same, n):
    qsa = gb10.qsa
    width = (n + 3) // 4
    data = torch.randn((1, n, 4, width), device="cuda")
    pos = torch.arange(n + 1, device="cuda")[None]
    for trial in range(3):
        if trial == 1:
            # Entire columns are identical after masking. Leave tie selection
            # to the same topk implementation on the same shape.
            data.zero_()
            pos = (pos - 31).clamp_min(0)
        elif trial == 2:
            data.normal_()
            data[:, ::5, :, -1] = -0.0
            data[:, ::7, :, 0] = torch.inf
            data[:, ::11, 0, 1] = torch.nan
            pos = torch.arange(n + 1, device="cuda")[None]
        limits = pos.new_empty(2 * n)
        power = 1 << (n - 1).bit_length()
        qsa._limits[(1,)](pos, limits, n, n, power)
        reference = data.relu().sum(-2) / math.sqrt(128)
        masked = torch.empty_like(reference)
        qsa._mask_scores[(n, (width + 255) // 256)](
            reference, limits, masked, n, width, 256
        )
        same(qsa._fold(data, limits), masked)
        same(qsa._from_heads(data, pos), qsa._select(reference, pos))


@pytest.mark.parametrize("n", [255, 256, 257, 319, 320, 321, 847, 2049, 4097, 8193])
@torch.inference_mode()
def test_scan_orders(gb10, same, n):
    pf = gb10.prefill

    def random(h):
        return torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16)

    q, k, v = random(16), random(16), random(32)
    decay = -torch.rand(1, n, 32, device="cuda") * 0.2
    beta = torch.rand(1, n, 32, device="cuda", dtype=q.dtype)
    start = torch.randn(1, 32, 128, 128, device="cuda")
    original = start.clone()
    args = pf._prepare(q, k, v, decay, beta, start)
    assert pf.chunk_scan.eligible(*args) == (n >= 256)
    if n >= 256:
        actual = pf.chunk_scan.scan(*args)
        expected = pf._loop(*args)
        same(actual[0], expected[0])
        same(actual[1], expected[1])
        assert actual[1].data_ptr() != start.data_ptr()
        same(start, original)
        assert not pf.chunk_scan.eligible(*args[:2], args[2].contiguous(), *args[3:])
        assert not pf.chunk_scan.eligible(*args[:-2], start.transpose(-1, -2), n)


@torch.inference_mode()
def test_scan_requires_checked_precision(gb10, monkeypatch):
    pf = gb10.prefill
    device = torch.device("cuda")
    a = torch.ones(1, 32, 4, 64, 128, device=device)
    b = a.transpose(-1, -2).contiguous().transpose(-1, -2)
    g = torch.ones(1, 32, 4, 64, 64, device=device)
    f = torch.ones(1, 32, 4, device=device)
    s = torch.ones(1, 32, 128, 128, device=device)
    args = (a, a, b, b, g, f, s, 256)
    assert pf.chunk_scan.eligible(*args)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    assert not pf.chunk_scan.eligible(*args)
