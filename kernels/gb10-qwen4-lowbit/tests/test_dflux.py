"""Independent token-space path check, including uncorrected winners."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import generate


def example(seed):
    g = torch.Generator().manual_seed(911 + seed)
    ids = torch.stack([torch.randperm(128, generator=g) * 1937 for _ in range(7)])
    base = torch.randn(7, 128, generator=g, dtype=torch.bfloat16)
    delta = torch.randn(7, 16, 16, generator=g, dtype=torch.bfloat16)
    if seed == 0:
        base.zero_()
        base[:, 1::2].fill_(-0.0)
        base[0, :16] = 10
        delta[0].fill_(-20)
        delta[1].fill_(20)
    if seed == 1:
        delta.zero_()
        for i in range(7):
            base[i, (0, 15, 16, 31, 32, 64, 127)[i]] = 64
    if seed == 2:
        base[0, 0] = float("inf")
        base[1].fill_(float("-inf"))
        base[2, :17] = torch.finfo(torch.bfloat16).tiny
        base[3, 35] = float("nan")
        base[4].fill_(-0.0)
        base[5] = torch.arange(128).short().view(torch.bfloat16)
        base[6, :] = 1
    return base, ids, delta


def oracle(base, ids, delta):
    # Recreate every position independently in token order. No sort by score
    # and no reliance on CUDA's tie preference for the topk of a full head.
    path = []
    corrected = base.float()
    for i in range(7):
        pred = (
            0
            if not i
            else next(
                (k for k, idx in enumerate(ids[i - 1, :16]) if idx == path[-1]), None
            )
        )
        corrected[i, :16] += delta[i, pred].float() if pred is not None else 0.0
        order = ids[i].argsort()
        path.append(ids[i, order][corrected[i, order].argmax()].item())
    return torch.tensor(path).view(7, 1), corrected


def same(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))


def test_cpu_reference(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux

    for i in range(37):
        inputs = example(i)
        same(dflux.reference(*inputs), oracle(*inputs))
    with pytest.raises(ValueError):
        dflux._path(*inputs)


def test_cli(monkeypatch, tmp_path):
    def parsed(args):
        raise LookupError(args)

    monkeypatch.setattr(generate, "grouped_conditions", parsed)
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", "root", "--dflux", str(tmp_path), "--dflux-bits", "4", "hello"],
    )
    with pytest.raises(LookupError) as info:
        generate.main()
    args = info.value.args[0]
    assert args.rust_draft and args.adaptive and args.capacity == 2048
    assert args.dflash == args.dflux == tmp_path
    api = Mock()
    api.dense.INT8_MODES = ("hybrid",)
    module = object()
    monkeypatch.setattr(generate, "package", lambda n: module)
    result = generate.options(api, SimpleNamespace(_gb10_dense="extended"), args)
    api.load_dflux.assert_called_once_with(
        Path("root"), tmp_path, rust=module, block_bits=4
    )
    assert result["draft"] is api.load_dflux.return_value
    api.load_dflash.assert_not_called()
    api.load_mtp.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        ["--dflux-bits", "8"],
        ["--dflux", "dir", "--capacity", "4096"],
        ["--dflux", "dir", "--dflash-depth", "7"],
        ["--dflux", "dir", "--dflash", "other"],
        ["--dflux", "dir", "--dflash-bits", "4"],
        ["--dflux", "dir", "--mtp-wide"],
        ["--dflux", "dir", "--engine", "classic"],
        ["--dflux", "dir", "--batch-size", "2"],
    ],
)
def test_cli_rejects(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["generate.py", "root", *flags, "x"])
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2


def test_guard_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux

    (tmp_path / "model.safetensors").write_bytes(b"unexpected model")
    with pytest.raises(ValueError, match="pinned"):
        dflux.load_dflux(tmp_path, tmp_path, rust=Mock())
    for kwargs in ({"block_bits": 5}, {"fused": 1}, {"block_bits": True}):
        with pytest.raises(ValueError, match="GB10"):
            dflux.load_dflux(tmp_path, tmp_path, rust=Mock(), **kwargs)


def test_cuda_path(gb10):
    from importlib import import_module

    api = import_module(gb10.__name__ + ".dflux")
    from contextlib import contextmanager

    @contextmanager
    def recording():
        mark = api.checks._CAPTURING.set(True)
        try:
            yield
        finally:
            api.checks._CAPTURING.reset(mark)

    raw = example(0)
    buffers = [t.cuda() for t in raw]
    api._qualify(buffers[0].device)
    same(api._path(*buffers), oracle(*raw))
    graph = torch.cuda.CUDAGraph()
    with recording(), torch.cuda.graph(graph):
        outputs = api._path(*buffers)
    for i in range(97):
        raw = example(i)
        for dst, src in zip(buffers, raw, strict=True):
            dst.copy_(src)
        for t in outputs:
            t.fill_(-47)
        graph.replay()
        expected = oracle(*raw)
        same(outputs, expected)
        same(api._path(*buffers), expected)
    for i in range(3):
        altered = buffers[:]
        altered[i] = altered[i][1:]
        with pytest.raises(ValueError):
            api._path(*altered)
        altered[i] = buffers[i].float()
        with pytest.raises(ValueError):
            api._path(*altered)
