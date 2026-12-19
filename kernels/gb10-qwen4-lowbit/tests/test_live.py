"""CPU bit order, Rust planner and the idle-row boundaries of both MoE stages."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def module(api, name):
    return importlib.import_module(api.__name__ + "." + name)


@pytest.mark.parametrize("width", (17, 25, 31, 32, 33, 50, 63, 64))
def test_signed_mask(kernel, width):
    batch = module(kernel, "batch")
    worker = batch.Batch.__new__(batch.Batch)
    worker._live = torch.zeros(1, dtype=torch.int64)
    for stride in (1, 2, 3, 5, 8, 16, 32, 63, 70):
        active = [i % stride == 0 for i in range(width)]
        for values in (active, [not flag for flag in active], active):
            worker._sync_live(iter(values))
            current = worker._live.item()
            assert [bool(current & (1 << j)) for j in range(width)] == values
            assert (current < 0) == (width == 64 and values[63])
            assert current == worker._mask_value
    worker._sync_live([False] * width)
    assert worker._live.item() == 0


def test_idle_preconditions(kernel):
    import generate

    batch = module(kernel, "batch")
    for n in (2, 8, 16, 65, 128):
        with pytest.raises(ValueError, match="17..64"):
            batch.Batch(None, n, skip_idle=True)
        with pytest.raises(ValueError, match="17..64"):
            generate.grouped_conditions(
                SimpleNamespace(batch_size=n, skip_idle_experts=True)
            )
    with pytest.raises(ValueError, match="17..64"):
        batch.Batch(None, 25, skip_idle=True, combine_experts=False)
    with pytest.raises(ValueError, match="17..64"):
        batch.Batch(None, 25, skip_idle=1)


def raw_plan(choices, active):
    groups = {}
    for row, experts in enumerate(choices):
        if active[row]:
            for j, key in enumerate(experts):
                groups.setdefault(key, []).append(8 * row + j)
    jobs = [[-1] * 9 for _ in range(8 * len(active))]
    for key, slots in groups.items():
        for n in range(0, len(slots), 8):
            part = slots[n : n + 8]
            jobs[part[0]][: len(part) + 1] = [key, *part]
    return jobs


@pytest.mark.parametrize("width", (17, 25, 31, 32, 33, 50, 63, 64))
def test_masked_jobs(gb10, width):
    batch = module(gb10, "batch")
    rows = [[255, 0, 17, 3, 127, i % 19, (2 * i) % 31, 219] for i in range(width)]
    ids = torch.tensor(rows, device="cuda", dtype=torch.long)
    binding = gb10.front.qualify(ids.device)
    mask = ids.new_empty(1)
    for bad in (
        mask.int(),
        mask.cpu(),
        mask.repeat(2),
        mask.view(1, 1),
        mask._neg_view(),
    ):
        with pytest.raises(ValueError, match="live mask"):
            gb10.front._gather(binding, ids, bad)
    with pytest.raises(ValueError, match="live mask"):
        gb10.front._gather(binding, ids[:16], mask)
    for active in [
        [True] * width,
        [False] * width,
        [i == width - 1 for i in range(width)],
        [i % 3 != 0 for i in range(width)],
        [i in {0, 7, 13, 19, 27, 31, 33, 47, 62, 63} for i in range(width)],
    ]:
        mask.fill_(batch._mask(active))
        got = gb10.front._gather(binding, ids, mask)
        assert got.tolist() == raw_plan(rows, active)


@pytest.mark.parametrize("width", (17, 50, 64))
def test_masked_experts(gb10, same, width):
    batch = module(gb10, "batch")
    moe = module(gb10, "moe")
    exp = module(gb10, "exponent")
    n = width
    ids = torch.rand(n, 9, device="cuda").topk(8).indices
    binding = gb10.front.qualify(ids.device)

    def value(*shape):
        return torch.randn(*shape, device=ids.device, dtype=torch.bfloat16) * 0.015625

    def layer(m, k):
        return exp.Exponents(value(9, m, k), binding)

    op = SimpleNamespace(
        experts=SimpleNamespace(up=layer(1024, 2048), down=layer(2048, 512))
    )
    mask = ids.new_empty(1)
    x = value(n, 1, 2048)
    tables = (value(65536), value(65536), None)
    terms = (value(n, 2048), value(n), value(n, 8).float(), ids)
    want = moe._finish(op, x, tables, *terms, gb10.front._gather(binding, ids))
    for flags in (
        [True] * n,
        [i == n - 1 for i in range(n)],
        [i % 2 == 1 for i in range(n)],
        [False] * n,
        [i % 5 == 0 for i in range(n)],
    ):
        mask.fill_(batch._mask(flags))
        jobs = gb10.front._gather(binding, ids, mask)
        got = moe._finish(op, x, tables, *terms, jobs, live=mask)
        active = torch.tensor(flags, device=ids.device).view(n, 1, 1)
        same(got, torch.where(active, want, 0.0))
