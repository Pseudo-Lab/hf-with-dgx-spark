"""Audit stable job order, all unused lanes, and every activation bit."""

from importlib import import_module

import pytest
import torch


def expected(ids, expert_major=False):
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
    if expert_major:
        rows.sort(key=lambda row: row[0])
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
@pytest.mark.parametrize("expert_major", [False, True])
def test_ranked_jobs(gb10, n, expert_major):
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
        a, other = routes._project(binding, labels, None, expert_major=expert_major)
        assert other is None
        b, p = routes._project(binding, labels, x, expert_major=expert_major)
        return a, b, p

    assert not gb10.front._EXPERT_MAJOR.get()
    with gb10.front.ranked_jobs(expert_major=expert_major):
        assert gb10.front._EXPERT_MAJOR.get() is expert_major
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
            raw = expected(item.tolist(), expert_major)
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
                compacted = gb10.front._compact(binding, legacy)
                if expert_major:
                    ids = compacted[:, 0]
                    order = torch.where(ids < 0, 256, ids).argsort(stable=True)
                    compacted = compacted[order]
                assert torch.equal(jobs, compacted)
                assert torch.equal(vec.view(torch.int16), packed.view(torch.int16))
    assert not gb10.front._RANKED_JOBS.get()
    assert not gb10.front._EXPERT_MAJOR.get()
    with pytest.raises(TypeError), gb10.front.ranked_jobs(expert_major=1):
        pass
    for ids in (labels.int(), labels.t(), labels[:128], labels[:, 1:]):
        with pytest.raises(ValueError):
            routes._project(binding, ids, None)
    for value in (x.float(), x[:, :2047], x.t(), x[:1]):
        with pytest.raises(ValueError):
            routes._project(binding, labels, value)


def test_expert_job_order():
    slots = [16, 3, 8, 1, 16, 3, 8, 1] * 256
    ranked = expected(slots, False)
    groups = expected(slots, True)
    assert ranked != groups
    assert all(x == -1 for x in groups[-1])
    assert [row[0] for row in groups[:64]] == [
        e for e in (1, 3, 8, 16) for _ in range(16)
    ]
    for e in (1, 3, 8, 16):
        assert [r for r in groups if r[0] == e] == [r for r in ranked if r[0] == e]
