"""Staged BF16 expert projections with checked, sorted Qwen4 routes."""

from importlib import import_module

import pytest
import torch


def pair(api, experts=16):
    dev = torch.device("cuda", torch.cuda.current_device())
    stage = import_module(api.__name__ + ".exponent_stage")
    binding = api.front.qualify(dev)
    assert binding is not None

    def build(m, k):
        raw = torch.randn((experts, m, k), device=dev, dtype=torch.bfloat16) * 0.03125
        # Alternate inline and out-of-line exponents and sign bits.
        raw[::2, 0].zero_()
        raw[1::2, 1].fill_(-0.0)
        raw[1::2, 2, ::64] *= 2**15
        raw[:, 3, ::128] *= 2**-30
        w = stage.exponent.Exponents(raw, binding)
        assert w.literals.numel()
        return w

    act = torch.nn.SiLU().eval()
    silu = act(torch.arange(65536, device=dev).short().view(torch.bfloat16))
    return stage, dev, binding, build(1024, 2048), build(2048, 512), act, silu


def routes(dev, n, experts=16):
    labels = torch.arange(experts - 8, experts, device=dev).repeat(n, 1)
    for j, count in enumerate((1, 2, 16, 17, 32, 33, 80)):
        labels[:count, j] = j
    return labels[torch.randperm(n, device=dev)]


@pytest.mark.parametrize("n", [13, 97, 8192, 8193, 32768])
def test_intermediates(gb10, same, n):
    stage, dev, binding, up, down, act, silu = pair(gb10)
    ids = routes(dev, n)
    index, plan = (
        gb10.kernels.schedule(ids, checked=True)
        if n <= 8192
        else gb10.kernels._extended_schedule(ids)
    )
    if n == 97:
        assert min(plan[2][:6]) > 0
    if n == 32768:
        assert plan[2][7] == n and any(
            int((plan[1][j][: plan[2][j]] >> 21).max()) & 1 for j in (4, 5)
        )
    x = torch.randn((n, 2048), device=dev, dtype=torch.bfloat16)

    def reference(x, w):
        raw = w.restore()
        return torch.nn.functional.grouped_mm(x, raw.transpose(1, 2), offs=plan[0][:16])

    for trial in range(3 if n == 97 else 1):
        if trial == 1:
            x.normal_().mul_(torch.finfo(x.dtype).tiny)
        elif trial == 2:
            x[0].fill_(float("nan"))
            x[1].fill_(float("inf"))
            x[2].fill_(-0.0)
        wide, inverse = gb10.front._fanout(binding, x, index)
        same(stage._inverse(binding, index), inverse)
        raw = reference(wide, up)
        del wide
        a, b = raw.chunk(2, -1)
        ref = act(a) * b
        del a, b, raw
        y = stage._project(binding, x, up, index, plan, silu)
        same(y, ref)
        z = stage._project(binding, y, down, index, plan, silu)
        same(z, reference(ref, down))


def test_enabled(gb10, same, monkeypatch):
    stage, dev, binding, up, down, act, silu = pair(gb10, 256)
    front = gb10.front
    n = 257
    x = torch.randn((n, 2048), device=dev, dtype=torch.bfloat16)
    labels = routes(dev, n, 256)
    weights = torch.randn((n, 8), device=dev).softmax(-1).bfloat16()

    def call(ids=labels, fn=act, w=weights):
        return front.routed(x, ids, w, up, down, fn)

    with front.active(binding, labels[:, 0][None]):
        original = call()
        assert torch.isfinite(original).all()
        with pytest.raises(ValueError), stage.enabled(silu[:-1]):
            pass
        with stage.enabled(silu), front.observe() as hits:

            def forbidden(*args, **kwargs):
                raise AssertionError("Reference launched on the warm path")

            monkeypatch.setattr(gb10.kernels, "unpack", forbidden)
            monkeypatch.setattr(stage.exponent.Exponents, "grouped", forbidden)
            monkeypatch.setattr(front, "_fanout", forbidden)
            monkeypatch.setattr(torch.nn.functional, "grouped_mm", forbidden)
            same(call(), original)
            assert hits.count("exp_staged") == hits.count("routed") == 1
            assert set(hits) >= {
                "exp_fused_one_up",
                "exp_one_down",
                "w3_inverse",
                *(
                    f"exp_fused_{size}_{side}"
                    for size in ("short", "mid", "long")
                    for side in ("up", "down")
                ),
            }
            with stage.enabled(silu):
                same(call(), original)
            for bad in (-1, 256, 2**32, 2**32 + 1):
                invalid = labels.clone()
                invalid[-1, -1] = bad
                with pytest.raises(ValueError, match="expert"):
                    call(ids=invalid)
            with pytest.raises(ValueError, match="multiplicity"):
                call(ids=torch.zeros_like(labels))
            with pytest.raises(ValueError):
                call(w=weights.float())
            with pytest.raises(ValueError), front.device_plan():
                call()
            with pytest.raises(ValueError), front.packed_prefill(False):
                call()
            for bad in (lambda y: y, torch.nn.SiLU(inplace=True)):
                with pytest.raises(ValueError, match="pointwise"):
                    call(fn=bad)
            h = act.register_forward_hook(lambda *args: None)
            try:
                with pytest.raises(ValueError, match="pointwise"):
                    call()
            finally:
                h.remove()
        assert front._EXP_GATE.get() is None

    with stage.enabled(silu), front.prompt_routes(), front.observe() as hits:
        monkeypatch.setattr(gb10.kernels, "schedule", forbidden)
        with front.active(binding, labels[:, 0][None]):
            same(call(), original)
            same(call(), original)
        assert hits.count("prompt_routes_512") == 2 and hits.count("job_transfer") == 1
        assert "w3_inverse" not in hits
        with (
            pytest.raises(ValueError, match="expert"),
            front.active(binding, labels[:, 0][None]),
        ):
            call(ids=torch.zeros_like(labels))
