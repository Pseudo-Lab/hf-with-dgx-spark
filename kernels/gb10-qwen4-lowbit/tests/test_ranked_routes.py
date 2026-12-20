"""Audit stable job order, all unused lanes, and every activation bit."""

from importlib import import_module

import pytest
import torch


def expected(ids):
    """Independent CPU reference in first-occurrence order."""
    rows = []
    pending = {}
    for j, e in enumerate(ids):
        if not 0 <= e < 256:
            continue
        if e not in pending:
            entry = [e]
            rows.append(entry)
            pending[e] = entry
        pending[e].append(j)
        if len(pending[e]) == 33:
            del pending[e]
    bound = 248 + len(ids) // 32
    assert len(rows) <= bound
    rows += [[] for _ in range(bound - len(rows))]
    return [r + [-1] * (33 - len(r)) for r in rows]


def patterns(n):
    t = torch.arange(8 * n)
    yield t.clamp_max(255)
    yield t % 8
    yield t % 256
    yield t // 33 % 256
    yield t // 31 % 256
    yield ((t % 37) * 31 + 17) % 256
    yield t * 0
    yield torch.randint(256, (8 * n,), generator=torch.Generator().manual_seed(313))


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_reference(kernel, n):
    routes = import_module(kernel.__name__ + ".ranked_routes")
    assert n in routes.WIDTHS
    assert not kernel.front._RANKED_JOBS.get()
    for i, row in enumerate(patterns(n)):
        table = expected(row.tolist())
        assert len(table) == kernel.front._job_bound(n * 8)
        if i == 0:
            assert table[-1][0] == 255
        assert sorted(x for v in table for x in v[1:] if x != -1) == list(range(n * 8))
    with pytest.raises(ValueError):
        routes._project(None, row.view(n, 8), None)


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_ranked_jobs(gb10, n):
    routes = import_module(gb10.__name__ + ".ranked_routes")
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)
    labels = torch.zeros(n, 8, dtype=torch.long, device=device)
    x = (
        torch.arange(n * 2048, device=device, dtype=torch.int32)
        .short()
        .view(n, 2048)
        .view(torch.bfloat16)
    )

    def both():
        a, other = routes._project(binding, labels, None)
        assert other is None
        b, p = routes._project(binding, labels, x)
        return a, b, p

    with gb10.front.ranked_jobs():
        assert gb10.front._RANKED_JOBS.get()
        both()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            solo, jobs, packed = both()
        seq = list(patterns(n))
        seq.append((seq[0] * 16777216).index_fill(0, torch.arange(0, n * 8, 5), -1))
        for i, item in enumerate(seq):
            labels.copy_(item.view(n, 8))
            x.view(torch.int16).bitwise_xor_(i + 1)
            solo.fill_(-77)
            jobs.fill_(-77)
            packed.zero_()
            g.replay()
            raw = expected(item.tolist())
            gold = torch.tensor(raw, dtype=torch.int32, device=device)
            assert torch.equal(solo, gold)
            assert torch.equal(jobs, gold)
            y = (
                x.view(torch.int32)
                .view(-1, 4, 4)
                .transpose(1, 2)
                .contiguous()
                .view(n, 1024)
            )
            assert torch.equal(packed.view(torch.int32), y)
            if i + 1 < len(seq):
                legacy, vec = gb10.front._gather(binding, labels, tile=32, activation=x)
                assert torch.equal(jobs, gb10.front._compact(binding, legacy))
                assert torch.equal(vec.view(torch.int16), packed.view(torch.int16))
    assert not gb10.front._RANKED_JOBS.get()
    for ids in (labels.int(), labels.t(), labels[:128], labels[:, 1:]):
        with pytest.raises(ValueError):
            routes._project(binding, ids, None)
    for value in (x.float(), x[:, :2047], x.t(), x[:1]):
        with pytest.raises(ValueError):
            routes._project(binding, labels, value)
