"""The private CUDA route scan must agree with an independent scalar schedule."""

from importlib import import_module

import pytest
import torch


def golden(ids):
    # Include malformed IDs. Safe temporary routes are always discarded
    # if any original ID is invalid or an expert has too many rows.
    flat = ids.flatten().tolist()
    groups = [[] for _ in range(256)]
    for slot, id in enumerate(flat):
        groups[id & 255].append(slot)
    bad = any(not 0 <= v <= 255 for v in flat)
    order = []
    endpoints = []
    rows = [[] for _ in range(6)]
    top = max(map(len, groups))
    for expert, bucket in enumerate(groups):
        n = len(bucket)
        order.extend(bucket)
        endpoints.append(len(order))
        if not n:
            continue
        if n < 17:
            rows[int(n != 1)].append(expert)
        else:
            for q in ((2 if n <= 80 else 4), (3 if n <= 32 else 5)):
                width = 32 if q < 4 else 64
                rows[q].extend(
                    expert + 256 * tile for tile in range((n + width - 1) // width)
                )
    sizes = [len(row) for row in rows] + [
        -1 if bad or top > len(ids) else len(flat),
        top,
    ]
    return order, endpoints, [r + [-1] * (768 - len(r)) for r in rows], sizes


def compare(api, ids):
    dev = ids.device
    binding = api.front.qualify(dev)
    routes = import_module(api.__name__ + ".prompt_routes")
    order, inv, offsets, jobs, summary = routes._assign(binding, ids)
    a, b, c, d = golden(ids)
    assert order.tolist() == a and order.dtype == torch.long
    assert inv[order].tolist() == list(range(ids.numel())) and inv.dtype == torch.int32
    assert offsets.tolist() == b and jobs.tolist() == c and summary.tolist() == d
    assert all(
        count <= limit
        for count, limit in zip(
            d[:6], api.kernels._job_limits(ids.numel())[:6], strict=True
        )
    )
    if d[6] < 0:
        with pytest.raises(ValueError, match="expert"):
            api.front._check_pending([summary])
    else:
        assert api.front._check_pending([summary]) == [d]


@pytest.mark.parametrize(
    "n", [13, 17, 32, 38, 81, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2045, 2048]
)
def test_prompt_schedule(gb10, n):
    ids = torch.arange(8 * n, device="cuda").view(n, 8) * 177 % 256
    compare(gb10, ids)
    # Dense skew, partial warps, all six job classes and exact boundaries.
    labels = ids % 8 + 248
    for col, count in enumerate((1, 2, 16, 17, 32, 33, 80)):
        labels[:count, col] = col
    compare(gb10, labels[torch.randperm(n, device="cuda")])
    if n in (13, 128, 513, 1025, 2048):
        for bad in (-1, 256, 2**32, -(2**63), 2**63 - 1):
            changed = ids.clone()
            changed[-1, -1] = bad
            compare(gb10, changed)
        compare(gb10, torch.zeros_like(labels))


def test_bounds(gb10):
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    table = import_module(gb10.__name__ + ".prompt_routes")
    x = torch.ones(38, 8, dtype=torch.long, device=dev)
    for v in (
        x.int(),
        x.cpu(),
        x.t(),
        x[:-27],
        x[:, :7],
        x.expand(2, -1, -1),
        x.repeat(54, 1),
    ):
        with pytest.raises(ValueError):
            table._assign(binding, v)
    with pytest.raises(RuntimeError), gb10.front.prompt_routes():
        pass
    with pytest.raises(RuntimeError):
        table.staged(binding, x)
