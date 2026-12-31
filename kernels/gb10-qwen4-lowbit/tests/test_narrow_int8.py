"""Native BF16 operands with prepared signed-byte projection tables."""

from importlib import import_module

import pytest
import torch


def test_contract(kernel):
    mod = import_module(kernel.__name__ + ".narrow_int8")
    assert len(set(mod.NAMES)) == 16
    for k, warps in mod.WARPS.items():
        assert len(warps) == 8 and set(warps) <= {1, 2, 4, 8}
        for n in range(10):
            assert mod.supports(torch.empty(n, 1, k)) == (1 <= n <= 8)
    assert not mod.supports(torch.empty(2, 512))
    with pytest.raises(ValueError, match="qualified"):
        mod.project(None, torch.empty(1, 2048), None)
    flag = kernel.front._NARROW_INT8
    assert flag.get() is False
    with pytest.raises(ValueError, match="boolean"), kernel.front.narrow_int8():
        assert flag.get() is True
        with kernel.front.narrow_int8(False):
            assert flag.get() is False
        assert flag.get() is True
        with kernel.front.narrow_int8(1):
            pass
    assert flag.get() is False


@torch.inference_mode()
def test_all_narrow(gb10, same):
    op = import_module(gb10.__name__ + ".narrow_int8")
    mod = op.signed
    device = torch.device("cuda", torch.cuda.current_device())
    b = gb10.front.qualify(device)
    from cuda.bindings import driver as cu

    assert mod._check(int(cu.cuCtxGetCurrent()[1]), device.index, narrow=True)

    def matrix(shape):
        w = mod.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.001, 0.3)
        mod.symmetric.transform(w, fragments=False)
        return mod.Matrix(w, w.shape, device), w.reference().view(-1, shape[-1])

    (q, q0), (z, z0), (out, out0) = map(matrix, (mod.Q, mod.Z, mod.OUT))
    for k, inputs, weights in (
        (2048, (q, z), (q0, z0)),
        (2048, (q,), (q0,)),
        (4096, (out,), (out0,)),
    ):
        x = torch.randn(8, 1, k, device=device, dtype=torch.bfloat16)
        x[1] = x[0].neg()
        x[2].fill_(-0.0)
        x[3, 0, ::16] *= 2**16
        x[4, :, 1::4] *= 2**-120

        def gold(x=x, weights=weights):
            return [
                torch.cat([torch.nn.functional.linear(t, w) for t in x.split(1)])
                for w in weights
            ]

        expected = gold()
        for n in range(1, 9):
            got = op.project(b, x[:n], *inputs)
            for t, g in zip(got if len(inputs) > 1 else (got,), expected, strict=True):
                same(t, g[:n])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = [op.project(b, x[:n], *inputs) for n in range(1, 9)]
        x[0].neg_()
        x[-1].zero_()
        graph.replay()
        expected = gold()
        for n, got in enumerate(captured, 1):
            for t, g in zip(got if len(inputs) > 1 else (got,), expected, strict=True):
                same(t, g[:n])
    with pytest.raises(ValueError, match="qualified"):
        op.project(b, x.view(8, 4096).t().contiguous().t(), out)
    with pytest.raises(ValueError, match="qualified"):
        op.project(b, x, out, z)
    out.low.zero_()
    assert not out.ready()
    with pytest.raises(ValueError, match="Stale"):
        op.project(b, x, out)
