"""Cache and projection checks for paired, down-only and gate/up-only layers."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import generate
import plans
import study


def expert(api, up, down):
    cfg = SimpleNamespace(_experts_implementation="auto")
    layer = SimpleNamespace(act_fn=torch.nn.functional.silu, config=cfg)
    return api.model.PackedExperts(layer, up, down)


def skeleton(api):
    def coded(shape):
        base = api.trellis.Expert(shape, 3, 128, "meta", cyclic=True)
        return api.partial.parity.Coded.empty(base, "h16")

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    stack = model.model.language_model = torch.nn.Module()
    stack.layers = torch.nn.ModuleList()
    for _ in range(40):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = expert(api, *(coded(s) for s in api.checks.PROJECTIONS))
        stack.layers.append(layer)
    return model.eval()


def test_meta_selection(kernel):
    model = skeleton(kernel)
    layers = [layer.mlp.experts for layer in model.model.language_model.layers]
    pairs = [(ex.up, ex.down) for ex in layers]
    # Reject a damaged last projection before modifying any earlier layer.
    layers[-1].down.base.group = 64
    with pytest.raises(ValueError):
        kernel.select_h16_(model, [1] * 40)
    assert all((ex.up, ex.down) == pair for ex, pair in zip(layers, pairs, strict=True))
    layers[-1].down.base.group = 128
    mask = [0, 1, 2, 3] * 10
    assert kernel.select_h16_(model, mask) is model
    assert generate.residual_plan(model) == "h16"
    mask[0] = 3
    assert model._gb10_h16_mask[0] == 0
    for i, (ex, (u, d)) in enumerate(zip(layers, pairs, strict=True)):
        assert ex.up is (u if i & 2 else u.base)
        assert ex.down is (d if i & 1 else d.base)
        assert ex._signature() == ex._storage
    kernel.partial.validate(layers, model._gb10_h16_mask, portable=True)
    with pytest.raises(ValueError):
        kernel.partial.validate(layers, mask, portable=True)
    with pytest.raises(ValueError):
        kernel.select_h16_(model, mask)
    with pytest.raises(ValueError):
        kernel.partial.validate(layers, (3,) * 40, portable=True)


def test_mask_and_cache_version(kernel):
    cache = kernel.cache
    spec = {"h16_mask": [1, 2] * 20, "group": 128, "compact": True, "sign_code": "h16"}
    plan = [[3, 3]] * 40
    assert cache._mask(cache.PARTIAL, spec, plan) == (1, 2) * 20
    for fmt in (cache.FORMAT, cache.TRELLIS, cache.CYCLIC, cache.PARITY):
        assert cache._mask(fmt, {}, plan) is None
        with pytest.raises(ValueError):
            cache._mask(fmt, spec, plan)
    with pytest.raises(ValueError):
        cache._mask(cache.PARTIAL, spec, [[2, 3]] * 40)
    for field, values in {
        "h16_mask": (
            None,
            1,
            [1] * 39,
            [0] * 40,
            [3] * 40,
            [True] * 40,
            [1.0] * 40,
            [-1] * 40,
            [4] * 40,
        ),
        "sign_code": ("e4", None),
        "compact": (False, 1),
        "group": (64, 128.0),
    }.items():
        for value in values:
            with pytest.raises(ValueError):
                cache._mask(cache.PARTIAL, dict(spec, **{field: value}), plan)
    for profile in plans.PARTIAL:
        assert study._from_h16(profile, True) is study.select_h16
        with pytest.raises(ValueError):
            study._from_h16(profile, False)


@pytest.mark.parametrize("mask", [1, 2])
@torch.inference_mode()
def test_mixed_route(gb10, same, mask):
    api = gb10
    h = importlib.import_module(api.__name__ + ".hproj")
    device = torch.device("cuda", torch.cuda.current_device())

    def make(m, k, coded):
        data = torch.randn(8, m, k, device=device, dtype=torch.bfloat16) * 0.015625
        base = api.trellis.pack(
            data, 3, 128, torch.ones(8, k, device=device), cyclic=True
        )
        base.scale.view(-1)[::3].neg_()
        if coded:
            base = api.partial.parity.Coded.empty(base, "h16")
            base.code.random_(-(1 << 31), 1 << 31)
        return base

    u = make(1024, 2048, mask & 2)
    d = make(2048, 512, mask & 1)
    ex = expert(api, u, d)
    a, b = u.reference(), d.reference()
    xs = []
    for n in (1, 3, 8, 12):
        x = torch.randn(n, 2048, device=device, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(8, device=device) for _ in range(n)])
        gates = torch.randn(n, 8, device=device, dtype=x.dtype)
        order = ids.flatten()
        z = torch.bmm(a[order], x.repeat_interleave(8, 0).unsqueeze(-1)).squeeze(-1)
        gate, up = z.chunk(2, -1)
        y = torch.bmm(b[order], (ex.act_fn(gate) * up).unsqueeze(-1))
        ref = (y.view(n, 8, 2048) * gates[:, :, None]).sum(1)
        same(ref, ex(x, ids, gates))
        xs.append((x, ids, gates, ref))
    for w in (u, d):
        if hasattr(w, "scheme"):
            h.transform(w)
        else:
            api.kernels.fragments.transform(w)
    ex._storage = ex._signature()
    for x, ids, gates, ref in xs:
        same(ref, ex(x, ids, gates))
