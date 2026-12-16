"""Slot reuse, admission waves, output order and cache boundaries on CPU."""

import importlib
import sys
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate

EOS = 248044


class Slot:
    def _load(self, cache, n):
        self.key = cache
        self.offset = 0
        self.length = n


def device(batch, width, seqs, limit=2048):
    # Every row carries an integer identity and its private offset.
    worker = batch.Batch.__new__(batch.Batch)
    worker.slots = [Slot() for _ in range(width)]
    worker.width = width
    worker.tokens = torch.zeros((width, 1), dtype=torch.long)
    worker.parks = 0

    def prefill(x):
        key = x[0, 0].item()
        if key == 1:
            worker.parks += 1
        return SimpleNamespace(cache=key, logits=torch.tensor([[[seqs[key][0]]]]))

    def replay():
        choices = []
        for s in worker.slots:
            assert s.length < limit
            s.offset += 1
            choices.append(seqs[s.key][min(s.offset, len(seqs[s.key]) - 1)])
        worker.current = torch.tensor(choices).view(-1, 1, 1)

    worker.runner = SimpleNamespace(
        _prefill=prefill,
        _pick=lambda x, f, t: x[:, -1],
        capacity=limit,
        busy=False,
        device=torch.device("cpu"),
    )
    worker.graph = SimpleNamespace(replay=replay)
    worker._score = lambda save: worker.current
    return worker


@pytest.mark.parametrize("cap", (1, 2, 7))
@pytest.mark.parametrize("save", (False, True))
def test_eos_new_admission_and_order(kernel, monkeypatch, cap, save):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    seqs = {
        1: [1],
        2: [EOS],
        3: [30, 31, EOS],
        4: [40, 248046],
        5: [EOS],
        6: [60, 61, 62, 63, 64, 65, 66],
        7: [70, EOS],
        8: [80, 81, EOS],
    }
    xs = [torch.tensor([[k, k]]) for k in range(2, 9)]
    worker = device(batch, 3, seqs)
    start = perf_counter_ns()
    result, raw = worker.generate_queue(xs, cap, output_logits=save)
    end = perf_counter_ns()
    assert not worker.runner.busy
    assert result == [seqs[i][:cap] for i in range(2, 9)]
    if save:
        assert [torch.cat(t).flatten().tolist() for t in raw] == result
    else:
        assert raw == [[] for _ in result]
    rows = list(
        generate.queue_records(
            3, xs, result, worker.events, worker.queue_steps, start, end
        )
    )
    assert [r["request_index"] for r in rows] == list(range(7))
    assert all(r["batch_tokens"] == sum(map(len, result)) for r in rows)
    if cap == 1:
        assert worker.queue_steps == 0 and [r["slot"] for r in rows] == [
            0,
            1,
            2,
            0,
            1,
            2,
            0,
        ]
    if cap == 7:
        assert [r["slot"] for r in rows] == [0, 1, 2, 0, 0, 2, 1]
        assert [r["first_step"] for r in rows] == [0, 0, 0, 0, 0, 1, 2]
        assert worker.queue_steps == 6
    with pytest.raises(ValueError):
        worker.generate_queue(xs[:1], 1)
    with pytest.raises(ValueError):
        worker.generate_queue(xs, 1, output_logits=0)
    worker.runner.capacity = 4096
    with pytest.raises(ValueError):
        worker.generate_queue(xs, 1)


def test_park_before_a_discarded_write(kernel):
    refill = importlib.import_module(kernel.__name__ + ".refill")
    batch = importlib.import_module(kernel.__name__ + ".batch")
    seqs = {1: [1], 2: [1, 2, 3, EOS], 3: [EOS], 4: [5, 6, 7, EOS]}
    worker = device(batch, 2, seqs, limit=5)
    # The first request starts near capacity and completes at exactly
    # five positions. The last request continues after the queue drains.
    out, _ = refill.run(
        worker,
        [torch.tensor([[2, 2]]), torch.tensor([[3]]), torch.tensor([[4]])],
        4,
        False,
    )
    assert out == [seqs[i] for i in (2, 3, 4)]
    # Allow a late admission after slot 1 takes two steps.
    seqs[3] = [41, 42, EOS]
    worker = device(batch, 2, seqs, limit=5)
    out, _ = refill.run(
        worker,
        [torch.tensor([[2, 2]]), torch.tensor([[3]]), torch.tensor([[4]])],
        4,
        False,
    )
    assert out == [seqs[i] for i in (2, 3, 4)]
    assert worker.parks == 1


def test_release_on_error_and_reuse(kernel, monkeypatch):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    worker = device(batch, 2, {1: [1], 2: [25, EOS]})
    with pytest.raises(KeyError):
        worker.generate_queue([torch.tensor([[2]]), torch.tensor([[7]])], 2)
    assert worker.runner.busy is False and not worker.events
    assert worker.generate_queue([torch.tensor([[2]])] * 3, 2)[0] == [[25, EOS]] * 3


def test_cli_compatibility_and_invalid_timeline():
    for n, size in [(1, 2048), (10, 4096)]:
        with pytest.raises(ValueError):
            generate.grouped_conditions(
                SimpleNamespace(refill=True, batch_size=n, capacity=size)
            )
    xs = [torch.ones((1, 2))] * 2
    clock = {
        "slot": 0,
        "start_ns": 1,
        "first_ns": 3,
        "last_ns": 5,
        "first_step": 0,
        "last_step": 1,
    }
    for bad in [
        dict(clock, slot=2),
        dict(clock, last_ns=7),
        dict(clock, first_ns=0),
        dict(clock, first_step=1),
    ]:
        with pytest.raises(RuntimeError):
            list(generate.queue_records(2, xs, [[1, 2]] * 2, [clock, bad], 1, 0, 6))


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("skip", (False, True))
def test_engine_and_auditor_agree_on_arbitrary_completions(
    kernel, monkeypatch, enabled, skip
):
    import random

    import refill_check
    import refill_run

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(refill_run.r, "clock", perf_counter_ns)
    gen = random.Random(74)
    for width in (17, 25, 50, 64) if skip else (2, 8, 25, 50):
        n = width * 4
        seqs = {1: [1]}
        inputs = []
        labels = []
        for index in range(n):
            k = index + 2
            seqs[k] = [k] * gen.randrange(0, 10) + [EOS]
            inputs.append(SimpleNamespace(input_ids=torch.tensor([[k, k, k]])))
            labels.append(
                {
                    "output_sha256": refill_run.accuracy.digest(seqs[k]),
                    "length": len(seqs[k]),
                }
            )
        worker = device(batch, width, seqs)
        if skip:
            worker._live = torch.empty(1, dtype=torch.int64)
        head = worker.runner.head = SimpleNamespace(projected=0)

        def replay(save, member=worker, counter=head):
            counter.projected += member.width
            return member.current

        worker._score = replay
        for order in (list(range(n)), list(reversed(range(n)))):
            record = refill_run.timed(worker, inputs, order, 10, enabled)
            refill_check.audit_segment(
                record, labels, order, 10, width, enabled, skip=skip
            )
            if skip:
                record["live_masks"][-1] = "ffffffffffffffff"
                with pytest.raises(ValueError, match="mask"):
                    refill_check.audit_segment(
                        record, labels, order, 10, width, enabled, skip=skip
                    )


@pytest.mark.parametrize("queued", (True, False))
def test_router_live_bits_follow_completion_and_reuse(kernel, monkeypatch, queued):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    seqs = {i: [i] * (i % 7) + [EOS] for i in range(2, 100)}
    width = 64
    worker = device(batch, width, seqs)
    worker._live = torch.empty(1, dtype=torch.int64)
    base = worker.graph.replay
    live = []

    def checked():
        bits = worker._live.item()
        live.append(bits)
        for j, s in enumerate(worker.slots):
            assert bool(bits & (1 << j)) == (s.offset < len(seqs[s.key]) - 1)
        base()

    worker.graph.replay = checked
    for ids in [list(seqs), list(reversed(seqs))]:
        keys = ids if queued else ids[:width]
        prompts = [torch.full((1, 2), key) for key in keys]
        method = worker.generate_queue if queued else worker.generate
        got, _ = method(prompts, 8)
        assert got == [seqs[key] for key in keys]
    assert any(v < 0 for v in live) and any(v >= 0 for v in live)
