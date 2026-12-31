"""Bound the device queues and reject invalid sorted label histories."""

import pytest
import torch


@pytest.mark.parametrize("n", [0, 65537, True, -1, 1.0])
def test_invalid_count(kernel, n):
    with pytest.raises(ValueError):
        kernel.kernels._job_limits(n)


def test_limits(kernel):
    limits = kernel.kernels._job_limits
    assert limits(65536) == (256, 256, 768, 256, 1638, 2048, 65536, 8192)
    # Per-expert slopes and caps imply each global bound by addition.
    for n in range(1, 8193):
        a, b, c, d, e, f, *_ = limits(n)
        assert all(
            cap >= size
            for cap, size in zip(
                (a, b, c, d, e, f),
                (
                    n == 1,
                    2 <= n <= 16,
                    (n + 31) // 32 if 17 <= n <= 80 else 0,
                    int(17 <= n <= 32),
                    (n + 63) // 64 if n > 80 else 0,
                    (n + 63) // 64 if n > 32 else 0,
                ),
                strict=True,
            )
        )
    assert all(0 <= x < 4096 for n in range(8, 65537, 8) for x in limits(n)[:6])


def test_scoped_plan(kernel):
    f = kernel.front
    prompt = torch.zeros((1, 49), dtype=torch.long)
    assert f._PENDING.get() is None
    with f.device_plan(), f.active(object(), prompt):
        sentinel = f._PENDING.get()
        assert sentinel == []
        with f.device_plan(False), f.active(object(), prompt):
            assert f._PENDING.get() is None
        assert f._PENDING.get() is sentinel
        with f.active(None, prompt):
            assert f._PENDING.get() is None
    assert f._PENDING.get() is None
    with pytest.raises(ValueError), f.device_plan(1):
        pass
    with (
        pytest.raises(ValueError, match="expert index"),
        f.device_plan(),
        f.active(object(), prompt),
    ):
        f._PENDING.get().append(torch.full((8,), -1))
    assert f._PENDING.get() is None and not f._DEVICE_PLAN.get()


@pytest.mark.parametrize(
    "n", [1, 13, 16, 17, 31, 32, 33, 49, 64, 65, 80, 81, 847, 2044, 3969, 8065, 8192]
)
@pytest.mark.parametrize("pattern", ["all", "unique", "mixed"])
def test_exact_schedule(gb10, n, pattern, same):
    if pattern == "all":
        ids = torch.arange(8, device="cuda").repeat(n, 1)
    elif pattern == "unique":
        ids = torch.arange(8 * n, device="cuda").remainder(256).view(n, 8)
    else:
        ids = torch.rand(n, 256, device="cuda").topk(8).indices
    prior, (offs, jobs, counts, *blocks) = gb10.kernels.schedule(ids)
    flags = []
    order, (offsets, slots, bounds, *tail) = gb10.kernels._device_schedule(ids, flags)
    same(prior, order)
    same(offs, offsets)
    assert blocks == tail and len(flags) == 1 and flags[0].tolist() == counts
    gb10.front._check_pending(flags)
    for old, new, active, limit in zip(
        jobs, slots, counts[:6], bounds[:6], strict=True
    ):
        assert active <= limit
        same(old[:active], new[:active])
        assert (new[active:] == -1).all()


@pytest.mark.parametrize("bad", [-1, 256, 1 << 32, -(1 << 32), None])
def test_untrusted_index(gb10, bad):
    if bad is None:
        ids = torch.zeros(8193, dtype=torch.long, device="cuda")
    else:
        ids = torch.arange(392, device="cuda").remainder(256)
        ids[311] = bad
    flags = []
    _, (offsets, _, _, _, _) = gb10.kernels._device_schedule(ids, flags)
    assert offsets[-1].item() == ids.numel()
    assert torch.diff(offsets).min().item() >= 0
    with pytest.raises(ValueError, match="expert index"):
        gb10.front._check_pending(flags)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_guarded_slots(gb10, paired, m, k, same):
    import importlib

    exp = importlib.import_module(gb10.__name__ + ".exponent")
    raw = torch.randn(13, m, k, dtype=torch.bfloat16, device="cuda") * 0.03125
    w = exp.Exponents(raw, gb10.front.qualify(raw.device), paired=paired)
    # All six queues and a final single-row control.
    counts = torch.tensor(
        [1, 2, 16, 17, 32, 33, 64, 65, 80, 81, 127, 129, 1], device=raw.device
    )
    labels = torch.repeat_interleave(torch.arange(13, device=raw.device), counts)
    checks = []
    _, plan = gb10.kernels._device_schedule(labels, checks)
    x = torch.randn((len(labels), k), dtype=raw.dtype, device=raw.device)
    want = torch.nn.functional.grouped_mm(x, raw.transpose(1, 2), offs=plan[0][:13])
    same(w.grouped(x, plan), want)
    gb10.front._check_pending(checks)
