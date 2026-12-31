"""Coverage of the private GB10 residual boundary and single-use handoff."""

from types import SimpleNamespace

import pytest
import torch


def example(n, mode):
    def z(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x, y, f = z(1, n, 8192), z(1, n, 2048), z(1, n, 4)
    weight = z(8192)
    if mode == "edges":
        weight[::7] = -1
        x[:, ::3] = -0.0
        y[:, ::3, ::2] = -0.0
        x[:, 1::3] *= 2.0**-125
        y[:, 1::3] *= 2.0**-129
        x[:, 2::3] *= 2.0**45
        y[:, 2::3] *= 2.0**42
    if mode == "cancel":
        f.fill_(-1)
        x.view(n, 4, 2048).copy_(y.view(n, 1, 2048))
        x[:, ::7, ::3] *= 1.0078125
    layer = SimpleNamespace(weight=weight, group_size=2048, eps=1.0e-6, training=False)
    return layer, x, y, f


def reference(layer, x, y, f):
    expected = x + (y.unsqueeze(-2) * f.unsqueeze(-1)).flatten(-2)
    raw = expected.float().unflatten(-1, (4, 2048))
    scaled = raw * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + 1.0e-6)
    return expected, (scaled.flatten(-2) * (1.0 + layer.weight.float())).bfloat16()


@pytest.mark.parametrize("enabled", [0, 1, "yes", None])
def test_only_booleans(kernel, enabled):
    with pytest.raises(TypeError), kernel.fused_residual(enabled):
        pass


def test_only_next_layer_and_current_scope(kernel):
    op = kernel.front.residual_norm
    layer = SimpleNamespace(weight=object())
    x, norm = object(), object()

    def original(a):
        return a

    with kernel.fused_residual() as hits:
        assert op._CALLS.get() is hits
        with kernel.fused_residual(False):
            assert op._CALLS.get() is None
        assert op._CALLS.get() is hits
        token = op._READY.set((layer, x, layer.weight, norm, hits))
        try:
            with kernel.front.active(None, torch.empty(1, 256)):
                assert op._consume(original, layer, x) is x
            assert op._consume(original, layer, x) is norm
            assert op._consume(original, layer, x) is x
            assert hits == {"consumed": 1}
            for kind in ("owner", "input", "weight", "scope"):
                op._READY.set((layer, x, layer.weight, norm, hits))
                other = (
                    SimpleNamespace(weight=layer.weight) if kind == "owner" else layer
                )
                value = object() if kind == "input" else x
                if kind == "weight":
                    layer.weight = object()
                if kind == "scope":
                    with kernel.fused_residual():
                        assert op._consume(original, other, value) is value
                else:
                    assert op._consume(original, other, value) is value
                assert op._READY.get() is None
            assert hits == {"consumed": 1}
        finally:
            op._READY.reset(token)
    assert op._CALLS.get() is None


@pytest.mark.parametrize("n", [256, 257, 1025, 8192, 30713, 32768])
@pytest.mark.parametrize("mode", ["random", "cancel", "edges"])
def test_joined_and_normalized(gb10, same, n, mode):
    op = gb10.front.residual_norm
    layer, x, y, f = example(n, mode)
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    expected, scaled = reference(layer, x, y, f)
    with (
        gb10.fused_residual() as calls,
        gb10.front.active(binding, torch.empty(1, n, device=x.device)),
    ):
        joined = gb10.front._inject(x, y, f, layer)
        same(joined, expected)

        def original(value):
            pytest.fail("Unused normalization")

        same(op._consume(original, layer, joined), scaled)
        assert calls == {"residual_norm": 1, "consumed": 1}
        assert op._READY.get() is None


@pytest.mark.parametrize("n", [255, 256])
def test_layout_guards(gb10, n):
    op = gb10.front.residual_norm
    layer, x, y, f = example(n, "random")
    assert op._eligible(layer, x, y, f) == (n == 256)
    if n == 255:
        return
    for value in (x, y, f, layer.weight):
        raw = torch.empty(value.numel() + 1, dtype=value.dtype, device=value.device)[
            1:
        ].view_as(value)
        assert not op._valid(raw, x.device, value.shape)
        assert not op._valid(value.float(), x.device, value.shape)
    assert not op._eligible(layer, x, y, f[:, :, :2])
    layer.group_size = 4096
    assert not op._eligible(layer, x, y, f)
    layer.group_size = 2048
    layer.eps = 1.0e-5
    assert not op._eligible(layer, x, y, f)


def test_capture_both_outputs(gb10, same):
    layer, x, y, f = example(1025, "random")
    op = gb10.front.residual_norm
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, norm = op._run(binding, x, y, f, layer.weight)
    for mode in ("random", "cancel", "edges"):
        l, a, b, c = example(1025, mode)
        x.copy_(a)
        y.copy_(b)
        f.copy_(c)
        layer.weight.copy_(l.weight)
        graph.replay()
        expected, scaled = reference(layer, x, y, f)
        same(out, expected)
        same(norm, scaled)
