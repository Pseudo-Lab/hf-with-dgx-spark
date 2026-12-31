from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel


@pytest.fixture(scope="session")
def kernel():
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


@pytest.fixture
def gpu(kernel):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GB10":
        pytest.skip("A GB10 host is required")
    torch.manual_seed(741)
    with torch.no_grad():
        yield kernel
