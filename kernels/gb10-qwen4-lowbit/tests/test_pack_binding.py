"""A file-first pack can precede the first PyTorch CUDA allocation."""

import importlib
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "start", ["warm", "null", "none", "stuck", "failed", "capturing"]
)
def test_first_binding(kernel, monkeypatch, start):
    import cuda.bindings.driver as cu

    pack = importlib.import_module(kernel.__name__ + ".pack_lossless")
    alloc = []
    calls = []
    launched = []
    device = torch.device("cuda", 0)

    def query():
        calls.append(1)
        if start == "failed":
            return cu.CUresult.CUDA_ERROR_INVALID_CONTEXT, None
        value = (
            711
            if start == "warm" or (alloc and start != "stuck")
            else (None if start == "none" else 0)
        )
        return cu.CUresult.CUDA_SUCCESS, value

    def functions(ctx, index):
        launched.append((ctx, index))
        return None, "ok"

    def allocate(size, *, dtype, device):
        alloc.append((size, dtype, device))

    monkeypatch.setattr(cu, "cuCtxGetCurrent", query)
    monkeypatch.setattr(
        pack,
        "torch",
        SimpleNamespace(
            empty=allocate,
            uint8=torch.uint8,
            cuda=SimpleNamespace(
                is_current_stream_capturing=lambda: start == "capturing"
            ),
        ),
    )
    monkeypatch.setattr(pack.checks, "supported", lambda d: d == device)
    monkeypatch.setattr(pack.front, "_functions", functions)
    if start in ("stuck", "failed", "capturing"):
        with pytest.raises(
            RuntimeError, match="eager" if start == "capturing" else "No current"
        ):
            pack.binding(device)
        assert not launched
    else:
        assert pack.binding(device) == "ok"
        assert launched == [(711, 0)]
    cold = start in ("null", "none", "stuck")
    assert alloc == ([(1, torch.uint8, device)] if cold else [])
    assert len(calls) == (0 if start == "capturing" else 2 if cold else 1)
