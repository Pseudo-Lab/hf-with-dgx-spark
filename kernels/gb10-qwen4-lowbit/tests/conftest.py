from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel


@pytest.fixture(scope="session")
def kernel():
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


@pytest.fixture
def gb10(kernel):
    with torch.inference_mode():
        if not torch.cuda.is_available() or not kernel.checks.supported(
            torch.device("cuda", torch.cuda.current_device())
        ):
            pytest.skip("Requires the pinned GB10 environment")
        torch.manual_seed(741)
        yield kernel


@pytest.fixture
def same():
    def compare(a, b):
        assert a.shape == b.shape and a.dtype == b.dtype
        # A one-element slice can be contiguous with a non-unit stride.
        # Give the byte view its own unit-stride axis even in that case.
        assert torch.equal(
            a.unsqueeze(-1).view(torch.uint8),
            b.unsqueeze(-1).view(torch.uint8),
        )

    return compare
