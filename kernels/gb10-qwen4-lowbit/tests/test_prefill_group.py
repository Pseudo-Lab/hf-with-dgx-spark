"""Packed prompts must keep routing order, per-slot state and FIFO starts."""

import importlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prefill_group_check as check


def module(kernel):
    return importlib.import_module(kernel.__name__ + ".prefill_group")


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 16])
def test_contiguous_groups_keep_boundaries(kernel, width):
    p = module(kernel)
    rng = random.Random(12)
    for _ in range(40):
        lengths = [rng.randint(1, 2100) for _ in range(rng.randint(0, 64))]
        parts = list(p.spans(lengths, width))
        assert [i for a, b in parts for i in range(a, b)] == list(range(len(lengths)))
        for a, b in parts:
            assert 0 < b - a <= width
            assert b - a == 1 or (min(lengths[a:b]) >= 13 and sum(lengths[a:b]) <= 2048)
    data = [13, 2035, 144, 1904, 200, 201, 717] * 4
    assert [b - a for a, b in p.spans(data, width)] == check.calls(data, width)


@pytest.mark.parametrize("width", [0, True, 17, 3.0])
def test_reject_group_limit(kernel, width):
    p = module(kernel)
    with pytest.raises(ValueError):
        list(p.spans([17], width))
    with pytest.raises(ValueError):
        list(p.spans([0], 8))
    with pytest.raises(ValueError):
        p.packed(None, [torch.ones(1, n) for n in (13, 2036)])
    with pytest.raises(ValueError):
        p.packed(None, [torch.ones(1, n) for n in (12, 22)])


def test_expert_reduction_preserves_own_shape_and_weights(kernel):
    rows = [
        torch.full((n, 2048), j + 1, dtype=torch.float32)
        for j, n in enumerate((13, 22, 427))
    ]
    calls = []

    def route(x):
        calls.append(len(x))
        return None, x[:, :8] * 2, x[:, :8].long() * 3

    def experts(x, ids, gates):
        assert len(x) == sum(len(y) for y in rows)
        assert torch.equal(ids, 3 * x[:, :8])
        assert torch.equal(gates, 2 * x[:, :8])
        return 7 * x

    op = SimpleNamespace(
        gate=route,
        experts=experts,
        shared_expert=lambda x: x + 0.5,
        shared_expert_gate=lambda x: x[:, :1],
    )
    got = module(kernel)._experts(op, rows)
    assert calls == [13, 22, 427]
    for i, result in enumerate(got):
        x = rows[i]
        assert torch.equal(result, (7 * x + torch.sigmoid(x[:, :1]) * (x + 0.5))[None])


def test_separate_cache_order_and_admission(kernel, monkeypatch):
    p = module(kernel)
    calls = []
    times = []
    committed = {}

    def prefill(x):
        n = x.size(1)
        calls.append([n])
        return SimpleNamespace(cache=n, logits=n + 5)

    def packed(runner, prompts):
        calls.append([x.size(1) for x in prompts])
        return [SimpleNamespace(cache=x.size(1), logits=x.size(1) + 5) for x in prompts]

    def bind(j):
        def load(cache, n):
            assert n == cache
            committed[j] = cache

        return SimpleNamespace(_load=load)

    monkeypatch.setattr(p, "packed", packed)
    group = SimpleNamespace(
        slots=[bind(j) for j in range(8)],
        prefill_group=3,
        runner=SimpleNamespace(_prefill=prefill),
    )
    lengths = [13, 235, 71, 11, 2048, 521, 135]
    xs = [torch.ones(1, n) for n in lengths]
    slots = [2, 3, 6, 4, 0, 7, 5]
    outputs = list(p.load(group, slots, xs, times.append))
    assert calls == [[13, 235, 71], [11], [2048], [521, 135]]
    assert times == slots and committed == dict(zip(slots, lengths, strict=True))
    assert outputs == [n + 5 for n in lengths]
    with pytest.raises(ValueError):
        list(p.load(group, slots, xs[1:]))


def test_qualification_guard_once(kernel, monkeypatch):
    b = importlib.import_module(kernel.__name__ + ".batch")
    p = module(kernel)
    calls = []
    fake = b.Batch.__new__(b.Batch)
    fake.runner = None
    monkeypatch.setattr(b, "_available", lambda r: None)
    monkeypatch.setattr(b, "_wide_ready", lambda r: None)
    monkeypatch.setattr(p, "qualify", calls.append)
    with pytest.raises(ValueError):
        fake.set_prefill_group(True)
    assert fake.set_prefill_group() is fake and not calls
    fake.set_prefill_group(8)
    fake.set_prefill_group(2)
    assert calls == [fake]


def test_cli_constraints():
    import generate

    a = SimpleNamespace(
        batch_size=8,
        prefill_group=4,
        engine="stream",
        mtp=None,
        dflash=None,
        capacity=2048,
        rust_experts=True,
    )
    generate.grouped_conditions(a)
    for key, v in (
        ("batch_size", 1),
        ("rust_experts", False),
        ("capacity", 32768),
        ("mtp", "wide"),
    ):
        with pytest.raises(ValueError):
            generate.grouped_conditions(SimpleNamespace(**(vars(a) | {key: v})))


def test_protocol_reject_tampering():
    order = list(range(64))
    expected = [{"prompt": 100, "output_sha256": str(j)} for j in order]
    item = {
        "count": 64,
        "requests": order,
        "output_sha256": list(map(str, order)),
        "ttft_ms": 1.0,
        "decode_ms": 1.0,
        "total_ms": 2.0,
    }
    row = {
        "step": 1,
        "group": 8,
        "full": check.ev.fingerprint(expected),
        "routed": 320,
        "plans": 320,
        "screened": 64 * 63,
        "peak_bytes": 1000,
        "groups": [8] * 8,
        "timed": [item],
    }
    check.verify_row(row, expected, 1, 100)
    for k, v in [
        ("full", "xxx"),
        ("routed", 2560),
        ("plans", 0),
        ("screened", 1),
        ("groups", [4] * 16),
        ("group", 8.0),
        ("timed", [item | {"requests": order[::-1]}]),
    ]:
        with pytest.raises(ValueError):
            check.verify_row(row | {k: v}, expected, 1, 100)


def grouped_routes(lengths):
    """Every request has a singleton and its own run of a selected length."""
    labels = []
    for j, n in enumerate(lengths):
        chunk = torch.arange(31, 39).repeat(n, 1)
        chunk[:, 0] = 254
        chunk[0, 1] = 255
        chunk[:, 2] = torch.arange(n) % 7
        chunk[:, 3] = torch.arange(n) % 13 + 128
        chunk[:, 4] = torch.arange(n) % 2 + 7
        chunk[:, 5] = torch.arange(n) % 27 + 49
        chunk[:, 6] = j + 91
        labels.append(chunk)
    return torch.cat(labels)


LENGTHS = (13, 15, 16, 17, 19, 20, 21, 22, 31, 32, 33, 63, 64, 80, 81, 129)


def test_independent_order_including_singletons_and_medium_runs(kernel):
    scheduler = module(kernel)
    for lengths in ((96, 100), LENGTHS, (128,) * 16, (13, 2035)):
        ids = grouped_routes(lengths)
        idx, counts, valid = scheduler._partition(ids, lengths)
        assert valid
        expected = [[] for _ in range((len(lengths) + 1) * 256)]
        offset = 0
        for prompt, m in enumerate(ids.split(lengths)):
            keys, order = m.flatten().sort()
            sizes = keys.bincount(minlength=256)
            for expert, index in zip(keys.tolist(), order.tolist(), strict=True):
                n = int(sizes[expert])
                pool = n in range(2, 17) or n > 80
                slot = expert + (0 if pool else 256 * (prompt + 1))
                expected[slot].append(offset + index)
            offset += keys.numel()
        assert counts.tolist() == [len(k) for k in expected]
        assert idx.tolist() == [i for group in expected for i in group]
        assert sorted(idx.tolist()) == list(range(ids.numel()))
    for bad in (-1, 256, 2**32):
        ids[0, 0] = bad
        assert not scheduler._partition(ids, lengths)[2]


@pytest.mark.parametrize("cluster", [False, True])
def test_gpu_mixed_plan_and_empty_lanes(gb10, cluster):
    scheduler = module(gb10)
    for lengths in ((13, 2035), LENGTHS, (128,) * 16):
        ids = grouped_routes(lengths).cuda()
        idx, (offsets, jobs, info, _, _) = scheduler.schedule(
            ids, lengths, cluster=cluster
        )
        _, counts, _ = scheduler._partition(ids.cpu(), lengths)
        assert offsets.tolist() == counts.cumsum(0).tolist()
        want = [[] for _ in range(6)]
        for slot, n in enumerate(counts.tolist()):
            if n == 0:
                continue
            if n == 1:
                want[0].append(slot)
                continue
            base = (slot % 256) + ((slot // 256) << 16)
            if n <= 16:
                want[1].append(base)
                continue
            for side, limit in enumerate((80, 32)):
                medium = slot >= 256 and n <= limit
                g, tile = (2, 32) if medium else (4, 64)
                want[g + side].extend(
                    base + 256 * step for step in range((n + tile - 1) // tile)
                )
        if cluster:
            for steps in want:
                steps.sort(key=lambda e: e % 256)
        assert info == list(map(len, want)) + [ids.numel(), int(counts.max())]
        assert [job[:m].tolist() for job, m in zip(jobs, info[:6], strict=True)] == want
        assert len(idx) == ids.numel()
    for bad in (-1, 256, 2**32):
        ids[0, 0] = bad
        with pytest.raises(ValueError):
            scheduler.schedule(ids, lengths)


@pytest.mark.parametrize("k,m", [(512, 2048), (2048, 1024)])
@pytest.mark.parametrize("paired,vector", [(False, False), (True, False), (True, True)])
def test_pooled_and_private_experts_match_separate_grouped_mm(
    gb10, same, k, m, paired, vector
):
    exp = importlib.import_module(gb10.__name__ + ".exponent")
    device = torch.device("cuda", torch.cuda.current_device())
    weights = torch.empty((256, m, k), device=device, dtype=torch.bfloat16).normal_(
        std=0.03
    )
    packed = exp.Exponents(
        weights, gb10.front.qualify(device), paired=paired, vectorized=vector
    )
    ids = grouped_routes(LENGTHS).to(device)
    data = torch.randn(ids.numel(), k, device=device, dtype=torch.bfloat16)
    expected = torch.empty(ids.numel(), m, device=device, dtype=data.dtype)
    start = 0
    for prompt in ids.split(LENGTHS):
        perm, local = gb10.kernels.schedule(prompt)
        positions = perm + start
        ref = torch.nn.functional.grouped_mm(
            data[positions], weights.transpose(1, 2), offs=local[0]
        )
        expected[positions] = ref
        start += prompt.numel()
    perm, fused = module(gb10).schedule(ids, LENGTHS)
    same(packed.grouped(data[perm], fused), expected[perm])
    # A single sort of all requests changes the target's reduction order.
    merged, naive = gb10.kernels.schedule(ids)
    assert not torch.equal(packed.grouped(data[merged], naive), expected[merged])


@pytest.mark.parametrize("width", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
def test_unchanged_head_fallback(kernel, width):
    p = module(kernel)
    rows = [
        torch.full((1, 1, 2048), j / 16, dtype=torch.bfloat16) for j in range(width)
    ]

    def op(x):
        return x[:, :, :16]

    runner = SimpleNamespace(model=SimpleNamespace(lm_head=op), front=None)
    for share in (False, True):
        out = p._heads(runner, rows, share=share)
        assert all(torch.equal(y, op(x)) for x, y in zip(rows, out, strict=True))
    for bad in (1, None):
        with pytest.raises(ValueError):
            p._heads(runner, rows, share=bad)
        with pytest.raises(ValueError):
            p.schedule(None, None, cluster=bad)


@pytest.mark.parametrize("bits", [12, 4])
def test_qualified_head_permutation_and_bits(gb10, same, bits):
    p = module(gb10)
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(28821)
    w = torch.randn(97, 2560, 2048, dtype=torch.bfloat16, generator=gen, device=device)
    encoded = (
        gb10.lossless.encode(w)
        if bits == 12
        else gb10.pack(w, 4, group=32, starts=1, steps=2)
    )
    gb10.lanes.transform(encoded)
    lm = gb10.PackedLinear(encoded).eval()
    runner = SimpleNamespace(
        model=SimpleNamespace(lm_head=lm), front=gb10.front.qualify(device)
    )
    xs = torch.randn((16, 1, 2048), dtype=torch.bfloat16, generator=gen, device=device)
    xs[1].zero_()
    xs[12].copy_(-xs[0])
    inputs = xs.split(1)
    expected = torch.cat(p._heads(runner, inputs, share=False))
    for n in range(2, 17):
        subset = inputs[:n][::-1]
        with gb10.front.observe() as calls:
            actual = p._heads(runner, subset)
        assert calls.count("shared_prompt_head") == 1
        assert len(actual) == n and all(x.shape == (1, 1, 248320) for x in actual)
        same(torch.cat(actual), expected[:n].flip(0))
    with pytest.raises(ValueError):
        p._heads(runner, [xs[0], xs[1]])
    with pytest.raises(ValueError):
        p._heads(runner, inputs[:1])
    lm.train()
    with pytest.raises(ValueError):
        p._heads(runner, inputs)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_private_packed_jobs_and_pooled_rows(gb10, same, m, k, bits):
    """A private expert number uses the local count and original tile offsets."""
    device = torch.device("cuda", torch.cuda.current_device())
    if bits == 4:
        packed = gb10.microscale.Expert((256, m, k), device)
        packed.low.random_(-(1 << 31), 1 << 31)
        packed.fragment_words = True
    else:
        w3 = importlib.import_module(gb10.__name__ + ".w3")
        packed = gb10.trellis.Expert((256, m, k), bits, 128, device, cyclic=True)
        packed.low.random_(-32768, 32768)
        packed.high.random_(-32768, 32768)
        packed.scale.uniform_(-0.05, 0.05)
        packed.column.uniform_(0.25, 1.75)
        w3.transform(packed, allow_w2=bits == 2)
    for lengths in (LENGTHS, (13, 2035)):
        ids = grouped_routes(lengths).to(device)
        data = torch.randn(ids.numel(), k, device=device, dtype=torch.bfloat16)
        expected = torch.empty(ids.numel(), m, device=device, dtype=data.dtype)
        start = 0
        for prompt in ids.split(lengths):
            perm, local = gb10.kernels.schedule(prompt)
            positions = perm + start
            expected[positions] = gb10.kernels.grouped(data[positions], packed, local)
            start += prompt.numel()
        assert torch.isfinite(expected).all()
        for cluster in (True, False):
            perm, fused = module(gb10).schedule(ids, lengths, cluster=cluster)
            actual = gb10.kernels.grouped(data[perm], packed, fused)
            same(actual, expected[perm])
            binding = gb10.front.qualify(device)
            with gb10.front.active(binding, ids.view(1, -1)):
                with gb10.front.observe() as calls:
                    changed = gb10.kernels.grouped(data[perm], packed, fused)
                same(changed, expected[perm])
                selected = set(calls).intersection(gb10.front._GROUP_WARPS)
                if bits == 2:
                    assert not selected
                elif lengths == LENGTHS:
                    suffix = "up" if k == 2048 else "down"
                    family = "w3" if bits == 3 else "p4"
                    assert selected == {
                        key
                        for key in gb10.front._GROUP_WARPS
                        if key.startswith(family + "_") and key.endswith("_" + suffix)
                    }
        if bits == 2 or lengths != LENGTHS:
            continue
        # The device-planned version launches unused, -1 padded jobs. Reject
        # writes beyond the live range and check every sorted output bit.
        perm, regular = gb10.kernels.schedule(ids)
        ordered = data[perm]
        reference = gb10.kernels.grouped(ordered, packed, regular)
        pending = []
        perm2, padded = gb10.kernels._device_schedule(ids, pending)
        same(perm2, perm)
        gb10.front._check_pending(pending)
        with gb10.front.active(binding, ids.view(1, -1)):
            with gb10.front.packed_prefill(False), gb10.front.observe() as disabled:
                same(gb10.kernels.grouped(ordered, packed, padded), reference)
            assert not set(disabled).intersection(gb10.front._GROUP_WARPS)
            with gb10.front.observe() as active:
                same(gb10.kernels.grouped(ordered, packed, padded), reference)
            assert set(active).intersection(gb10.front._GROUP_WARPS)
            with pytest.raises(ValueError, match="aligned"):
                gb10.kernels.grouped(ordered[:, ::2], packed, padded)


def test_packed_switch_is_scoped(kernel):
    front = kernel.front
    assert front._GROUP_NATIVE.get()
    with front.packed_prefill(False):
        assert not front._GROUP_NATIVE.get()
        with front.packed_prefill(True):
            assert front._GROUP_NATIVE.get()
        assert not front._GROUP_NATIVE.get()
    assert front._GROUP_NATIVE.get()
    with pytest.raises(ValueError), front.packed_prefill(1):
        pass


def test_group_bounds_and_poisoned_extent(kernel):
    graph = importlib.import_module(kernel.__name__ + ".group_graph")
    groups = module(kernel)
    for invalid in ((14,), (13,) * 17, (13, 12), (True, 100), (13, 2036), [13, 13]):
        with pytest.raises(ValueError):
            groups._job_bounds(invalid)
    for lengths in ((13,) * 16, (13, 2035), (8 * 16,) * 16, (13, 14)):
        limits = groups._job_bounds(lengths)
        assert all(0 < n <= 4096 for n in limits[:6])
        assert limits[6:] == (8 * sum(lengths),) * 2
        graph.verify([limits] * 40, limits)
        for k in range(8):
            for value in (-1, limits[k] + 1):
                record = list(limits)
                record[k] = value
                with pytest.raises(RuntimeError):
                    graph.verify([limits] * 39 + [record], limits)
        with pytest.raises(RuntimeError):
            graph.verify([limits] * 39, limits)


def test_graph_reuse_is_ordered_and_private(kernel, monkeypatch):
    p = module(kernel)
    logs = []

    def stamp(v):
        logs.append(v)
        return [SimpleNamespace(cache=0, logits=3)] * 2

    group = SimpleNamespace(
        runner=None,
        slots=[SimpleNamespace(_load=lambda *args: None)] * 4,
        prefill_group=2,
        _prefill_groups={(13, 14): SimpleNamespace(replay=lambda x: stamp("graph"))},
    )
    monkeypatch.setattr(p, "packed", lambda *a: stamp("ordinary"))
    xs = [torch.ones((1, n)) for n in (13, 14, 14, 13)]
    assert list(p.load(group, range(4), xs)) == [3] * 4
    assert logs == ["graph", "ordinary"]


def test_padded_group_jobs(gb10):
    graph = importlib.import_module(gb10.__name__ + ".group_graph")
    p = module(gb10)
    for lengths in (LENGTHS, (13, 2035), (128,) * 16):
        ids = grouped_routes(lengths).cuda()
        idx, (offsets, jobs, sizes, _, _) = p.schedule(ids, lengths)
        records = []
        mark = gb10.front._PENDING.set(records)
        try:
            with graph.pending():
                idx2, (offs2, padded, bounds, _, _) = p.schedule(ids, lengths)
                ids[-1, 7] = 1 << 32
                p.schedule(ids, lengths)
            assert records[0].tolist() == sizes and int(records[1][6]) < 0
            assert torch.equal(idx, idx2) and torch.equal(offsets, offs2)
            for j, (part, other) in enumerate(zip(jobs, padded, strict=True)):
                n = sizes[j]
                assert n <= bounds[j] and torch.equal(part[:n], other[:n])
                assert bool((other[n:] == -1).all())
        finally:
            gb10.front._PENDING.reset(mark)
