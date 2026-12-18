"""Compare one-pass prefix tiling with explicit byte truncation and permutation."""

from importlib import import_module

import pytest
import torch
from test_progressive import levels


@pytest.mark.parametrize("k", [512, 2048])
def test_cuda_tiling(gb10, k):
    mod = import_module(gb10.__name__ + ".progressive")
    m = 1024 if k == 2048 else 2048
    raw = torch.randint(0, 256, (3, m, k // 32, 16), dtype=torch.uint8, device="cuda")
    ids = torch.tensor([[0, 1, 2, 2, 1, 0, 2, 0]], device="cuda")
    x = torch.randn(1 if k == 2048 else 8, k, dtype=torch.bfloat16, device="cuda")
    prepared = {}
    for bits in (2, 3, 4):
        table = levels(bits, "cuda")
        ref = mod.prepare(raw[..., : bits * 4].contiguous(), table, bits)
        for stored in range(bits, 5):
            stream = raw[..., : stored * 4].contiguous()
            got = mod.load_prefix(stream, table, bits)
            assert torch.equal(ref.low, got.low) and torch.equal(ref.table, got.table)
            assert torch.equal(
                ref.project(x, ids).view(torch.int16),
                got.project(x, ids).view(torch.int16),
            )
            if stored > bits:
                stream = stream.clone()
                stream[..., bits * 4 :] = 0
                assert torch.equal(got.low, mod.load_prefix(stream, table, bits).low)
        prepared[bits] = ref
    linked = mod.share_two(prepared[3], levels(2, "cuda"))
    assert linked.low.data_ptr() == prepared[3].low.data_ptr()
    assert torch.equal(linked.low, prepared[2].low)
    assert torch.equal(linked.table, prepared[2].table)
    del prepared[3]
    assert torch.equal(
        linked.project(x, ids).view(torch.int16),
        prepared[2].project(x, ids).view(torch.int16),
    )
    offset = torch.zeros(raw.numel() + 1, device="cuda", dtype=torch.uint8)[1:].view(
        raw.shape
    )
    for t, b in ((raw[..., :8].contiguous(), 3), (raw[..., 1:], 2), (offset, 3)):
        with pytest.raises(ValueError):
            mod.load_prefix(t, levels(b, "cuda"), b)
    with pytest.raises(ValueError):
        mod.share_two(prepared[4], levels(2, "cuda"))
    with pytest.raises(ValueError):
        mod.load_prefix(raw, levels(2, "cuda").zero_(), 2)
