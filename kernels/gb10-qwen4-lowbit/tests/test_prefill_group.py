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
        "screened": 64 * 63,
        "peak_bytes": 1000,
        "groups": [8] * 8,
        "timed": [item],
    }
    check.verify_row(row, expected, 1, 100)
    for k, v in [
        ("full", "xxx"),
        ("routed", 2560),
        ("screened", 1),
        ("groups", [4] * 16),
        ("group", 8.0),
        ("timed", [item | {"requests": order[::-1]}]),
    ]:
        with pytest.raises(ValueError):
            check.verify_row(row | {k: v}, expected, 1, 100)
