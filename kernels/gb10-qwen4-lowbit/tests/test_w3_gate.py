"""Compare every activated gate word before down projection and every final MoE row."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from test_staged_prefill import _fused_pair

MODES = ("serial", "shared", "twin")


def test_warp_settings(kernel):
    f = kernel.front
    for name, d in (
        ("bad", 4),
        ("twin", True),
        ("shared", 1),
        ("shared", 4.0),
        ("serial", 16),
        (None, 4),
    ):
        with pytest.raises(ValueError), f._gated_experts(name, warps=d):
            pass
    with f._gated_experts("shared"):
        with f._gated_experts("twin", warps=2):
            assert f._W3_GATE.get() == ("twin", 2)
        assert f._W3_GATE.get() == ("shared", 4)
    assert f._W3_GATE.get() is None


@pytest.mark.parametrize(
    "n,narrow",
    [
        (2, False),
        (2, True),
        (3, True),
        (4, True),
        (5, True),
        (6, True),
        (7, True),
        (8, True),
        (8, False),
        (9, True),
        (16, False),
    ],
)
def test_gate(gb10, same, n, narrow):
    dev, binding, cols, up, down, _, silu = _fused_pair(gb10)
    f = gb10.front
    w3 = import_module(gb10.__name__ + ".w3")
    moe = import_module(gb10.__name__ + ".moe")
    x = torch.randn(n, 2048, device=dev, dtype=torch.bfloat16)
    labels = torch.arange(8, device=dev).repeat(n, 1)
    # Shared and unique experts, two jobs per expert at n>8.
    labels[1::2, 4:] += 248
    labels[:, 1] += 8 * torch.arange(n, device=dev)
    with f.narrow_experts(narrow), f._column_tiles(cols):
        for trial in range(3 if n == 8 else 1):
            if trial == 1:
                x.normal_().mul_(torch.finfo(x.dtype).tiny)
                x[0, ::2] = -0.0
                x[1, ::8] = 0.0
            if trial == 2:
                x[0].fill_(float("nan"))
                x[1].fill_(float("inf"))
                x[2].fill_(-float("inf"))
                x[3].fill_(0.0)
                x[4].fill_(-0.0)
                x[5].fill_(torch.finfo(x.dtype).max)
            mapped, vectors = f._gather(binding, labels, activation=x)
            z = w3.project(vectors, up, labels, mapped, vectors=True)
            mid = x.new_empty((n * 8, 512))
            moe._activate[(n * 32,)](z, silu, mid, VECTORS=True, num_warps=1)
            ref = w3.project(mid, down, labels, mapped, vectors=True)
            for mode in MODES:
                for d in (2, 4, 8):
                    with f.observe() as calls:
                        actual = w3._gated(vectors, up, labels, mapped, silu, (mode, d))
                    layout = "narrow" if n <= 8 and narrow else "vectors"
                    assert calls == [f"w3_{layout}_gate_{mode}"]
                    same(actual, mid)
                    same(w3.project(actual, down, labels, mapped, vectors=True), ref)
        if n == 2:
            for args in (
                (vectors, down, labels, mapped, silu, ("serial", 4)),
                (vectors, up, labels, mapped[:-1], silu, ("serial", 4)),
                (vectors, up, labels, mapped, silu[:-1], ("serial", 4)),
                (vectors, up, labels, mapped, silu, ("serial", 1)),
                (vectors, up, labels, mapped, silu, None),
                (vectors, up, labels[:1], mapped, silu, ("serial", 4)),
                (vectors, up, labels, mapped, silu, ("x", 4)),
            ):
                with pytest.raises(ValueError):
                    w3._gated(*args)


@pytest.mark.parametrize("n,narrow", [(2, True), (8, True), (8, False), (16, False)])
def test_fused_replay(gb10, same, n, narrow):
    dev, binding, cols, up, down, _, silu = _fused_pair(gb10)
    f = gb10.front
    moe = import_module(gb10.__name__ + ".moe")
    op = SimpleNamespace(experts=SimpleNamespace(up=up, down=down))

    def rand(*shape):
        return torch.randn(*shape, device=dev, dtype=torch.bfloat16)

    x = rand(n, 1, 2048)
    labels = torch.arange(8, device=dev).repeat(n, 1)
    values, weights, gates = rand(n, 2048), rand(n), rand(n, 8).float().softmax(-1)
    tables = (silu, rand(65536), None)

    def run():
        jobs, v = moe._jobs(binding, op, x, labels)
        return moe._finish(
            op, x, tables, values, weights, gates, labels, jobs, vectors=v
        )

    with f.w3_vectors(), f._column_tiles(cols), f.narrow_experts(narrow):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for mode in MODES:
                with f._gated_experts(mode):
                    for _ in range(3):
                        run()
                    graph = torch.cuda.CUDAGraph()
                    with (
                        f.observe(graph_only=True) as calls,
                        torch.cuda.graph(graph, stream=stream),
                    ):
                        mark = gb10.checks._CAPTURING.set(True)
                        try:
                            out = run()
                        finally:
                            gb10.checks._CAPTURING.reset(mark)
                    layout = "narrow" if narrow else "vectors"
                    assert calls == [
                        "gather_vectors",
                        f"w3_{layout}_gate_{mode}",
                        f"w3_{layout}_down",
                    ]
                for ids in (
                    torch.arange(8, device=dev).repeat(n, 1),
                    torch.rand(n, 256, device=dev).topk(8).indices,
                    torch.rand(n, 11, device=dev).topk(8).indices,
                ):
                    labels.copy_(ids)
                    x.normal_()
                    expected = run()
                    assert torch.isfinite(expected).all()
                    out.fill_(float("nan"))
                    graph.replay()
                    same(out, expected)
        torch.cuda.current_stream().wait_stream(stream)
