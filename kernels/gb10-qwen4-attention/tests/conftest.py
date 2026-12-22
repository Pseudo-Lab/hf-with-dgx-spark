from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel


@pytest.fixture(scope="session")
def kernel():
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


@pytest.fixture
@torch.no_grad()
def gb10(kernel):
    if not torch.cuda.is_available() or not kernel.integration.supported(
        torch.empty(0, device="cuda")
    ):
        pytest.skip("Requires the pinned inference backend on NVIDIA GB10")
    torch.manual_seed(741)
    return kernel.integration


@pytest.fixture
def same():
    def compare(left, right):
        assert (left.dtype, left.shape) == (right.dtype, right.shape)
        assert torch.equal(
            left.flatten().contiguous().view(torch.uint8),
            right.flatten().contiguous().view(torch.uint8),
        )

    return compare
