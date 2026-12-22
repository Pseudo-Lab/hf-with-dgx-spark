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
        # Qwen's single-position reference starts at an aligned address.
        # Exercise both layouts in Rust. The unaligned PyTorch reduction
        # has a separate witness in test_projection_alignment.
        return torch.cat(
            [
                torch.nn.functional.linear(v, b.view(-1, b.size(-1)))
                for v in a.clone().split(1)
            ]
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


def test_narrow_rounding(gb10, same):
    # Terms in one lane. Products are integer multiples of 2**-150,
    # half the least positive FP32 value. RN at each multiply and
    # addition gives a different BF16 word than an FP32 FMA.
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)
    for m, k in [(2048, 4096), (8192, 2048), (4096, 2048)]:
        raw = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        x = raw.new_zeros((8, k))
        x[:, :128:32] = raw.new_tensor(
            [2.0**-133, -(2.0**-133), 2.0**-132, -(2.0**-132)] * 2
        ).unsqueeze(1)
        raw[:, :128:32] = raw.new_tensor([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)])
        ref = torch.cat([torch.nn.functional.linear(v, raw) for v in x.split(1)])
        # All signs and both scales must survive as the least
        # positive or negative BF16 subnormal in every channel.
        words = raw.new_tensor([1, -32767] * 4, dtype=torch.int16)
        same(ref.view(torch.int16), words[:, None].expand_as(ref).contiguous())
        w = raw.view(-1, 2048, k)
        for vec in (False, True):
            layer = mod.Projection(w, binding, vectorized=vec)
            for narrow in (False,) if vec else (False, True):
                with mod.narrow(dev, narrow):
                    for n in (1, 2, 4, 6, 8):
                        same(layer.linear(x[:n]), ref[:n])
            if k == 4096:
                layer.share_input = False
                same(layer.linear(x[:1]), ref[:1])
            if m == 8192:
                direct = mod.QKV(w, binding, vectorized=vec)
                same(direct.linear(x[:1]), ref[:1])


def test_projection_alignment(gb10, same):
    """Keep an aligned reference even for a sliced input.

    The source address can change PyTorch's reduction tree for K=4096.
    Two triples put the surviving one on different sides of the tree.
    """
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)
    w = torch.zeros(mod.EXTRA["out_proj"], device=dev, dtype=torch.bfloat16)
    indices = [[0, 16, 32], [0, 1, 2]]
    triple = w.new_tensor([2.0**26, -(2.0**26), 1.0])
    for i, cols in enumerate(indices):
        w[0, i, cols] = triple
    matrix = mod.Projection(w, binding)
    k = w.shape[-1]
    data = w.new_ones(8 * k + 8)
    expected = w.new_zeros((8, 2048))
    expected[:, 0] = 1.0
    examples = {}
    for start in range(9):
        x = data[start : start + 8 * k].view(8, k)
        assert x.data_ptr() % 16 == 2 * (start % 8)
        original = torch.nn.functional.linear(x[:1], w.view(-1, k))
        if start % 8 == 0:
            same(original, expected[:1])
        examples[start] = original[0, :2].tolist()
        for enabled in (False, True):
            with mod.narrow(dev, enabled):
                for n in (1, 2, 4, 6, 8):
                    same(matrix.linear(x[:n]), expected[:n])
    # This installation has distinct misaligned controls. A future BLAS
    # may legitimately select the canonical reduction for every offset.
    assert examples[0] == examples[8] == [1.0, 0.0]
    print("F.linear by BF16 offset", examples)
