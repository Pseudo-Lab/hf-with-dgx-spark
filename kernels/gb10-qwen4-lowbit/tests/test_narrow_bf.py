"""Short, unvectorized, BF16 target projection kernels."""

from collections import Counter
from importlib import import_module

import pytest
import torch


def test_modes(gb10):
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    assert mod._NARROW.get() is None
    with pytest.raises(ValueError, match="boolean"), mod.narrow(dev, 1):
        pass
    with mod.narrow(dev):
        assert mod._NARROW.get() is True
        with mod.narrow(dev, False):
            assert mod._NARROW.get() is False
        assert mod._NARROW.get() is True
    assert mod._NARROW.get() is None


def test_narrow_target(gb10, same):
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)

    def make(shape):
        raw = torch.randn(shape, device=dev, dtype=torch.bfloat16) / 32
        raw[:, ::211] = 0
        raw[:, 5, ::128] = -0.0
        raw[:, 8, 1::2] *= 2.0**-125
        raw[:, 9, :] *= 2.0**17
        return raw

    q, z, out = map(
        make, (mod.QKV.shape, mod.EXTRA["in_proj_z"], mod.EXTRA["out_proj"])
    )
    packed = mod.QKV(q, binding)
    query = mod.Projection(q, binding)
    gate = mod.Projection(z, binding)
    output = mod.Projection(out, binding)

    def trial(k):
        x = torch.randn(8 * k + 1, device=dev, dtype=q.dtype)[1:].view(8, k)
        x[0] = -0.0
        x[1] *= 2.0**-122
        x[2, 1::2] *= -3
        return x

    x, y = trial(2048), trial(4096)

    def ref(a, b):
        return torch.cat(
            [torch.nn.functional.linear(v, b.view(-1, b.size(-1))) for v in a.split(1)]
        )

    expect = ref(x, q), ref(x, z), ref(y, out)
    paths = Counter()
    with mod.narrow(dev):
        for n in range(1, 9):
            with gb10.front.observe() as hits:
                main, extra = mod.joint(x[:n], packed, gate)
                same(main, expect[0][:n])
                same(query.linear(x[:n]), expect[0][:n])
                same(extra, expect[1][:n])
                same(gate.linear(x[:n]), expect[1][:n])
                same(output.linear(y[:n]), expect[2][:n])
            if n > 1:
                paths.update(
                    v for v in hits if v.partition(":")[0] in ("joint", "query", "out")
                )
    assert sum(paths.values()) == 3 * 7
    assert {k.partition(":")[2] for k in paths if ":narrow_bf_" in k} == {
        v[0] for v in mod._TARGETS.values()
    }
