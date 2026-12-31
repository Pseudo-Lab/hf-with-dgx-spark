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


@pytest.mark.parametrize("window", [0, 1, 2, 3, 7, 8, 17, 256])
@pytest.mark.parametrize("cap", [1, 2, 7])
@pytest.mark.parametrize("save", [False, True])
def test_prefill_window_fifo_and_early_delivery(kernel, monkeypatch, window, cap, save):
    from queue import SimpleQueue

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    sequences = {
        1: [1],
        2: [EOS],
        3: [3, 13, EOS],
        4: [4, EOS],
        5: [5, 6, 7, 8, 9, 10, EOS],
        6: [248046],
        7: [7, 8, 9, EOS],
        8: [8, 18, EOS],
        9: [9, 10, EOS],
        10: [EOS],
    }
    inputs = [torch.full((1, 13 + i), i, dtype=torch.int64) for i in range(2, 11)]
    stream = SimpleQueue()
    worker = device(batch, 3, sequences)
    worker.prefill_group = 3
    calls = []

    def joint(runner, prompts):
        calls.append(len(prompts))
        return [runner._prefill(x) for x in prompts]

    monkeypatch.setattr(batch.prefill_group, "packed", joint)
    replay = worker.graph.replay

    def check_first():
        if window >= len(inputs):
            assert stream.qsize() == len(inputs)
        replay()

    worker.graph.replay = check_first
    start = perf_counter_ns()
    out, raw = worker.generate_queue(
        inputs, cap, output_logits=save, prefill_ahead=window, first_tokens=stream
    )
    end = perf_counter_ns()
    events = worker.events.copy()
    assert not worker.runner.busy
    assert out == [sequences[i][:cap] for i in range(2, 11)]
    assert [stream.get_nowait() for _ in out] == [(i, t[0]) for i, t in enumerate(out)]
    assert stream.empty()
    if save:
        assert [torch.cat(t).flatten().tolist() for t in raw] == out
    if window >= 9:
        assert calls == [3, 3, 3]
    records = list(
        generate.queue_records(3, inputs, out, events, worker.queue_steps, start, end)
    )
    worker.graph.replay = replay
    expected = worker.generate_queue(inputs, cap)[0]
    assert expected == out
    for prior, current, ids, record in zip(
        worker.events, events, out, records, strict=True
    ):
        for key in ("slot", "first_step", "last_step"):
            assert prior[key] == current[key]
        assert current["start_ns"] <= current["first_ns"] <= current["last_ns"]
        if window:
            assert 0 <= current["prepared_step"] <= current["first_step"]
            assert current["first_ns"] <= current["admit_ns"] <= end
            assert record["decode_admission_seconds"] >= record["ttft_seconds"]
        if len(ids) > 1:
            assert current["first_ns"] <= current["second_ns"] <= current["last_ns"]
            if window:
                assert current["admit_ns"] <= current["second_ns"]
        else:
            assert (
                current["first_ns"] == current["last_ns"] and "second_ns" not in current
            )
    if cap > 1 and window >= 9:
        assert any(e["prepared_step"] < e["first_step"] for e in events)
        assert max(e["first_ns"] for e in events) < min(e["admit_ns"] for e in events)


def test_prefill_window_rejects_unsafe_replay_and_cleans_up(kernel, monkeypatch):
    from queue import SimpleQueue

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    worker = device(batch, 2, {1: [1], 2: [25, EOS]})
    ok = torch.tensor([[2]])
    xs = [ok, ok]
    for bad in (True, None, 1.2, 257, -1):
        with pytest.raises(ValueError, match="window"):
            worker.generate_queue(xs, 2, prefill_ahead=bad)
    with pytest.raises(ValueError, match="SimpleQueue"):
        worker.generate_queue(xs, 2, first_tokens=[])
    worker.runner._prefill_graphs = {1: object()}
    with pytest.raises(ValueError, match="graphs"):
        worker.generate_queue(xs, 2, prefill_ahead=2)
    worker.runner._prefill_graphs.clear()
    delivered = SimpleQueue()
    with pytest.raises(KeyError):
        worker.generate_queue(
            [ok, torch.tensor([[7]])], 2, prefill_ahead=2, first_tokens=delivered
        )
    assert not worker.runner.busy and not worker.events
    assert delivered.get_nowait() == (0, 25)
    assert worker.generate_queue(xs, 2, prefill_ahead=256)[0] == [[25, EOS]] * 2
    with pytest.raises(ValueError, match="--refill"):
        generate.grouped_conditions(
            SimpleNamespace(refill=False, batch_size=2, capacity=2048, prefill_ahead=8)
        )


@pytest.mark.parametrize("window", [0, 8, 256])
@pytest.mark.parametrize("reverse", [False, True])
def test_timed_slot_and_window_audit(kernel, monkeypatch, window, reverse):
    import packed_queue_run as runner
    import queue_ahead_check as audit

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(runner.r, "clock", perf_counter_ns)
    keys = range(2, 252)
    seqs = {k: [k, k, EOS] for k in keys}
    xs = [SimpleNamespace(input_ids=torch.tensor([[k, k]])) for k in keys]
    labels = [
        {"length": 3, "output_sha256": runner.accuracy.digest(seqs[k])} for k in keys
    ]
    worker = device(batch, 50, seqs)
    worker._live = torch.empty(1, dtype=torch.int64)
    worker.set_prefill_group(1)
    order = audit.base.fifo.inputs("kmmlu", 4 if reverse else 0)
    s = runner.timed(worker, xs, order, 32, ahead=window)
    result = audit.segment("kmmlu", s, labels, window, reverse)
    assert audit.timing([result])["with_second"] == 250
    for key in (
        "second_ns",
        "start_ns",
        "first_ns",
        "last_ns",
        *(("admit_ns", "prepared_step") if window else ()),
    ):
        keep = s["items"][126][key]
        s["items"][126][key] = -1
        with pytest.raises(ValueError):
            audit.segment("kmmlu", s, labels, window, reverse)
        s["items"][126][key] = keep
    s["delivered"] -= 1
    with pytest.raises(ValueError, match="delivery"):
        audit.segment("kmmlu", s, labels, window, reverse)


def test_slot_before_release(kernel, monkeypatch):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    seqs = {
        1: [1],
        2: [EOS],
        3: [31, 32, EOS],
        4: [42, 43, 44, 45],
        5: [EOS],
        6: [60, EOS],
    }
    worker = device(batch, 2, seqs)
    prompts = [torch.tensor([[k] * k]) for k in range(2, 7)]
    seen = {}

    def save(i, slot):
        assert i not in seen
        seen[i] = (slot.key, slot.length)

    with pytest.raises(ValueError, match="inspect_final"):
        worker.generate_queue(prompts, 3, inspect_final=save)
    with pytest.raises(ValueError, match="inspect_final"):
        worker.generate_queue(prompts, 3, output_logits=True, inspect_final=True)

    def stop(i, slot):
        raise RuntimeError("validation stopped")

    with pytest.raises(RuntimeError, match="validation stopped"):
        worker.generate_queue(prompts, 3, output_logits=True, inspect_final=stop)
    assert not worker.runner.busy
    ids, _ = worker.generate_queue(prompts, 3, output_logits=True, inspect_final=save)
    assert seen == {j: (j + 2, j + 2 + len(row) - 1) for j, row in enumerate(ids)}
    assert ids == [seqs[k][:3] for k in range(2, 7)]


@pytest.mark.parametrize("emit", [False, True])
def test_first_group_is_visible_before_next_prefill(kernel, monkeypatch, emit):
    from queue import SimpleQueue

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    sequences = {
        1: [1],
        2: [EOS],
        3: [3, EOS],
        4: [4, 5, EOS],
        5: [5, 6, EOS],
        6: [EOS],
        7: [7, EOS],
    }
    data = [torch.full((1, 13), i, dtype=torch.int64) for i in range(2, 8)]
    worker = device(batch, 4, sequences)
    worker.prefill_group = 2
    q = SimpleQueue()
    counts = []

    def joint(runner, prompts):
        counts.append(q.qsize())
        return [runner._prefill(x) for x in prompts]

    monkeypatch.setattr(batch.prefill_group, "packed", joint)
    result, scores = worker.generate_queue(
        data, 4, output_logits=True, first_tokens=q, emit_groups=emit
    )
    assert [sequences[i] for i in range(2, 8)] == result
    assert counts[:2] == [0, 2 if emit else 0]
    assert [q.get_nowait() for _ in data] == [(i, v[0]) for i, v in enumerate(result)]
    assert all(
        torch.cat(v).flatten().tolist() == out
        for v, out in zip(scores, result, strict=True)
    )
    assert q.empty()
    for options in (
        {"emit_groups": True},
        {"emit_groups": True, "first_tokens": q, "prefill_ahead": 2},
        {"emit_groups": 1, "first_tokens": q},
    ):
        with pytest.raises(ValueError):
            worker.generate_queue(data, 4, **options)
    assert not worker.runner.busy


def test_state_flush_before_reuse_and_callback(kernel, monkeypatch):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda runner: None)
    seqs = {
        2: [20, 21, EOS],
        3: [30, EOS],
        4: [40, 41, 42, 43, EOS],
        5: [EOS],
        6: [60, 61, 62, EOS],
    }
    worker = device(batch, 2, seqs)
    seen = []

    class Updates:
        depth = 0

        def replay(self, g):
            self.depth += 1
            g.replay()

        def finish(self):
            self.depth = 0

    worker._state_plan = plan = Updates()
    original = Slot._load

    def check(slot, cache, n):
        assert not plan.depth
        original(slot, cache, n)

    monkeypatch.setattr(Slot, "_load", check)

    def inspect(i, s):
        assert not plan.depth
        seen.append((i, s.key))

    x = [torch.tensor([[key]]) for key in seqs]
    result, _ = worker.generate_queue(x, 7, output_logits=True, inspect_final=inspect)
    assert result == list(seqs.values())
    assert sorted(seen) == list(enumerate(seqs))
    assert not plan.depth and not worker.runner.busy

    def fail(*args):
        raise ArithmeticError

    worker._score = fail
    with pytest.raises(ArithmeticError):
        worker.generate_queue(x, 7)
    assert not plan.depth and not worker.runner.busy


@pytest.mark.parametrize("ahead", [0, 1, 3, 7])
@pytest.mark.parametrize("cap", [1, 4])
def test_logit_observer_and_abort(kernel, monkeypatch, ahead, cap):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda _: None)
    seqs = {
        1: [1],
        2: [EOS],
        3: [30, 31, EOS],
        4: [41, 42, 43, 44],
        5: [EOS],
        6: [60, EOS],
        7: [70, 71, 72, EOS],
    }
    prompts = [torch.tensor([[k] * k]) for k in range(2, 8)]
    worker = device(batch, 2, seqs)

    def run(**kw):
        return worker.generate_queue(prompts, cap, prefill_ahead=ahead, **kw)

    ids, old = run(output_logits=True)
    assert [torch.cat(r).flatten().tolist() for r in old] == ids
    for wrong in ("hash", True, 42):
        with pytest.raises(ValueError, match="inspect_logits"):
            run(inspect_logits=wrong)
    with pytest.raises(ValueError, match="inspect_logits"):
        run(inspect_logits=lambda i, row: None, output_logits=True)

    def reject(i, row):
        if row.item() == (31 if cap > 1 else EOS):
            raise RuntimeError("observation aborted")

    with pytest.raises(RuntimeError, match="observation aborted"):
        run(inspect_logits=reject)
    assert not worker.runner.busy
    recorded = [[] for _ in prompts]
    final = {}

    def inspect(i, row):
        assert i not in final
        recorded[i].append(row.item())
        row.fill_(1)

    def close(i, slot):
        assert i not in final
        assert (
            slot.key == i + 2
            and slot.length == prompts[i].numel() + len(recorded[i]) - 1
        )
        final[i] = list(recorded[i])

    outputs, values = run(inspect_logits=inspect, inspect_final=close)
    assert outputs == ids == recorded == [final[i] for i in range(len(prompts))]
    assert values == [[] for _ in ids] and not worker.runner.busy


@pytest.mark.parametrize("limit", [1, 2, 5])
@pytest.mark.parametrize("window", [0, 1, 4])
def test_committed_notifications(kernel, monkeypatch, limit, window):
    from queue import SimpleQueue

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    seqs = {
        1: [1],
        2: [EOS],
        3: [30, 31, EOS],
        4: [40, 248046],
        5: [EOS],
        6: [60, 61, 62, 63, 64],
        7: [70, EOS],
        8: [80, 81, EOS],
    }
    data = [torch.full((1, 13), i, dtype=torch.long) for i in range(2, 9)]
    worker = device(batch, 3, seqs)
    stream = SimpleQueue()
    early = SimpleQueue()
    result, _ = worker.generate_queue(
        data, limit, token_stream=stream, first_tokens=early, prefill_ahead=window
    )
    expected = [seqs[i][:limit] for i in range(2, 9)]
    assert result == expected
    seen = [[] for _ in expected]
    finished = set()
    while not stream.empty():
        i, token, last = stream.get_nowait()
        assert type(i) is int and type(token) is int and type(last) is bool
        assert i not in finished
        seen[i].append(token)
        if last:
            finished.add(i)
    assert seen == expected and finished == set(range(len(data)))
    assert [early.get_nowait() for _ in data] == [
        (i, t[0]) for i, t in enumerate(expected)
    ]
    assert early.empty()
    for params in (
        {"token_stream": True},
        {"token_stream": stream, "first_tokens": stream},
        {"token_stream": stream, "emit_groups": True, "prefill_ahead": 2},
    ):
        with pytest.raises(ValueError):
            worker.generate_queue(data, limit, **params)
    assert not worker.runner.busy


def test_stream_each_group(kernel, monkeypatch):
    from queue import SimpleQueue

    batch = importlib.import_module(kernel.__name__ + ".batch")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    seqs = {1: [1], 2: [EOS], 3: [30, 31, EOS], 4: [40, 248046], 5: [EOS]}
    data = [torch.full((1, 13), i, dtype=torch.long) for i in range(2, 6)]
    worker = device(batch, 4, seqs)
    worker.prefill_group = 2
    stream = SimpleQueue()
    depths = []

    def joint(runner, prompts):
        depths.append(stream.qsize())
        return [runner._prefill(x) for x in prompts]

    monkeypatch.setattr(batch.prefill_group, "packed", joint)
    worker.generate_queue(data, 3, token_stream=stream, emit_groups=True)
    assert depths == [0, 2]
    assert [stream.get_nowait() for _ in range(4)] == [
        (0, EOS, True),
        (1, 30, False),
        (2, 40, False),
        (3, EOS, True),
    ]
