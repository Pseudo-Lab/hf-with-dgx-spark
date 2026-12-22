"""Audit stable job order, all unused lanes, and every activation bit."""

from importlib import import_module

import pytest
import torch


def expected(ids, expert_major=False, width=32):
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
        if len(pending[e]) == width + 1:
            del pending[e]
    bound = 256 + (len(ids) - 256) // width
    assert len(rows) <= bound
    if expert_major:
        rows.sort(key=lambda row: row[0])
    rows += [[] for _ in range(bound - len(rows))]
    return [r + [-1] * (width + 1 - len(r)) for r in rows]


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


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_broad_cpu(n):
    slots = torch.arange(n * 8).clamp_max(255).tolist()
    raw = expected(slots, True, 64)
    assert len(raw) == 252 + n // 8
    assert all(len(t) == 65 for t in raw)
    assert raw[-1][0] == 255
    assert sorted(i for row in raw for i in row[1:] if i != -1) == list(range(n * 8))


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_broad_jobs(gb10, n):
    routes = import_module(gb10.__name__ + ".ranked_routes")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    labels = torch.zeros(n, 8, dtype=torch.long, device=dev)
    x = torch.zeros(n, 2048, dtype=torch.bfloat16, device=dev)

    def launch():
        return routes._project(binding, labels, x, expert_major=True, width=64)

    with gb10.front.ranked_jobs(expert_major=True, width=64):
        assert gb10.front._JOB_WIDTH.get() == 64
        with gb10.front.ranked_jobs():
            assert gb10.front._JOB_WIDTH.get() == 32
        assert gb10.front._JOB_WIDTH.get() == 64
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            jobs, vec = launch()
        t = torch.arange(8 * n)
        for item in [*patterns(n), t // 63, t // 65, t - 4096, t << 32]:
            labels.copy_(item.view(n, 8))
            x.view(torch.int16).random_(-32768, 32768)
            jobs.fill_(-77)
            graph.replay()
            gold = torch.tensor(
                expected(item.tolist(), True, 64), device=dev, dtype=torch.int32
            )
            assert torch.equal(jobs, gold)
            assert torch.equal(
                vec.view(torch.int32),
                x.view(torch.int32)
                .view(-1, 4, 4)
                .transpose(1, 2)
                .contiguous()
                .view(n, 1024),
            )
    assert gb10.front._JOB_WIDTH.get() == 32
    for major, width in [(True, False), (True, 16), (False, 64), (True, 65)]:
        with (
            pytest.raises(ValueError),
            gb10.front.ranked_jobs(expert_major=major, width=width),
        ):
            pass


@torch.inference_mode()
@pytest.mark.parametrize("up", [True, False])
def test_broad_projection(gb10, up):
    routes = import_module(gb10.__name__ + ".ranked_routes")
    exp = import_module(gb10.__name__ + ".exponent")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    m, k = (1024, 2048) if up else (2048, 512)
    rng = torch.Generator(device=dev).manual_seed(97)

    def sample(*shape):
        return (
            torch.randn(*shape, generator=rng, device=dev, dtype=torch.bfloat16)
            * 0.0625
        )

    raw = sample(16, m, k)
    raw[::2, 0].zero_()
    raw[1::2, 0].fill_(-0.0)
    weights = exp.Exponents(raw, binding)
    for n in (256, 512, 1024):
        counts = [1, 3, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129]
        counts.append(n * 8 - sum(counts))
        ids = torch.repeat_interleave(torch.arange(16), torch.tensor(counts))
        ids = (
            ids[torch.randperm(n * 8, generator=torch.Generator().manual_seed(215))]
            .view(n, 8)
            .to(dev)
        )
        x = sample(n if up else n * 8, k)
        x[1::4] *= 2.0**-125
        a, _ = routes._project(binding, ids, None)
        b, _ = routes._project(binding, ids, None, expert_major=True, width=64)
        ref = weights.project(x, ids, mapped=a)
        got = weights.project(x, ids, mapped=b)
        packed = x.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(x)
        if up:
            other, packed = routes._project(binding, ids, x)
            assert torch.equal(other, a)
        vector = weights.project(packed, ids, mapped=a, vector_input=True)
        assert torch.equal(vector.view(torch.int16), ref.view(torch.int16))
        with pytest.raises(TypeError):
            weights.project(packed, ids, mapped=a, vector_input=1)
        with pytest.raises(ValueError):
            weights.project(packed, ids, mapped=b, vector_input=True)
        with pytest.raises(ValueError):
            bad = x.new_empty(x.numel() + 2)[2:].view_as(x)
            weights.project(bad, ids, mapped=a, vector_input=True)
        assert torch.isfinite(ref).all()
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
        for invalid in (b[:-1], b[:, 1:], b.long(), b[:, ::2], b.t()):
            with pytest.raises(ValueError):
                weights.project(x, ids, mapped=invalid)


@torch.inference_mode()
def test_vector_context(gb10):
    # cuCtxGetCurrent can be null when this test runs first under
    # compute-sanitizer. Establish the same context as a loaded model.
    torch.empty(1, device="cuda")
    f = gb10.front
    with pytest.raises(TypeError), f.ranked_jobs(bf16_vectors=1):
        pass
    for width in (32, 64):
        with (
            pytest.raises(ValueError),
            f.ranked_jobs(bf16_vectors=True, expert_major=True, width=width),
        ):
            pass
    with f.ranked_jobs(bf16_vectors=True):
        assert f._BF16_JOB_VECTORS.get()
        with f.ranked_jobs():
            assert not f._BF16_JOB_VECTORS.get()
        assert f._BF16_JOB_VECTORS.get()
    assert not f._BF16_JOB_VECTORS.get()
