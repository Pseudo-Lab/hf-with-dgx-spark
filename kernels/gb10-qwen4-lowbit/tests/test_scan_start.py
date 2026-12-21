"""Test the all-finite first-chunk shortcut on raw FP32 planes."""

from importlib import import_module
from pathlib import Path

import pytest
import torch

from kernels import get_local_kernel


@pytest.mark.parametrize("which", ["q", "keys"])
def test_nonfinite(gb10, which):
    # Move one exceptional FP32 word through each of the 8192 tile
    # locations. Each CTA sees just one exception so no missed word
    # can be hidden by another warp's predicate.
    att = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    m = import_module(att.__name__ + ".membership")
    dev = torch.device("cuda", torch.cuda.current_device())
    f = m._loaded(dev)
    span = torch.tensor(
        [(i * 64, 64, i) for i in range(4)], device=dev, dtype=torch.int32
    )
    tiles = 4 * 32
    q = torch.zeros((tiles, 8192), device=dev, dtype=torch.float32)
    k = torch.zeros_like(q)
    keys = torch.zeros_like(q)
    v = torch.ones_like(q)
    decay = torch.ones((tiles,), device=dev)
    intra = torch.zeros((tiles, 4096), device=dev)
    source = q if which == "q" else keys

    def run(name):
        state = q.new_empty((4, 32, 128, 128))
        out = q.new_empty((4, 64, 32, 128), dtype=torch.bfloat16)
        m._launch(
            f[name],
            128,
            128,
            q,
            k,
            keys,
            v,
            intra,
            decay,
            span,
            state,
            out,
            rows=4,
            control=(256 << 32) | 4 if name == "delta_scan_flat" else 4,
        )
        return out, state

    def compare():
        ref = run("delta_scan_rows")
        fast = run("delta_scan_start")
        flat = run("delta_scan_flat")
        for a, b, c in zip(ref, fast, flat, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            assert torch.equal(a.view(torch.uint8), c.view(torch.uint8))
        return fast

    finite = torch.tensor(
        [0, -2147483648, 1, -2147483647, 0x7F7FFFFF, -0x800001],
        dtype=torch.int32,
        device=dev,
    )
    channel = torch.arange(8192, device=dev)
    source.view(torch.int32).copy_(finite[channel % 6].expand_as(source))
    out, state = compare()
    assert not out.view(torch.uint8).any() and not state.view(torch.uint8).any()
    special = torch.tensor(
        [0x7F800000, -0x800000, 0x7FC00000, 0x7F800001, -0x7FFFFF],
        device=dev,
        dtype=torch.int32,
    )
    rows = torch.arange(tiles, device=dev)
    for i in range(8192 // tiles):
        source.zero_()
        source.view(torch.int32)[rows, rows + tiles * i] = special[(i + rows) % 5]
        out, state = compare()
        assert out.isnan().any()
        if which == "keys":
            assert state.isnan().all()
        else:
            assert not state.view(torch.uint8).any()
