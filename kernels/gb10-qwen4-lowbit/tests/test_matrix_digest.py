"""Verify that bounded staging preserves every bit in the operand digest."""

import hashlib
import sys
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy
import h16_run
import wiki_trace


@pytest.mark.parametrize("size", [1, 31, 256, 4097, 131072, 131073])
def test_digest(size):
    # All BF16 bit patterns, including signed zero and NaNs, in a strided view.
    x = (
        torch.arange(65536, dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
        .view(256, 256)
        .T
    )
    digest = hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()
    buf = torch.empty(size, dtype=torch.uint8)
    assert wiki_trace.digest(x, buf) == accuracy.checksum(x) == digest


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_stream(device):
    refs = []

    def operand(i):
        return torch.full((8 * 2**20 + i,), i, dtype=torch.uint8, device=device)

    def emit(i):
        assert all(ref() is None for ref in refs)
        x = operand(i)
        refs.append(weakref.ref(x))
        return x

    assert h16_run.matrix_digests([3, 4, 5], emit) == [
        accuracy.checksum(operand(i)) for i in (3, 4, 5)
    ]
