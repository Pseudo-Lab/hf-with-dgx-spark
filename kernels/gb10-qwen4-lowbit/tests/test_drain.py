"""Exercise shorter captures and state migration without a checkpoint."""

import importlib
from time import perf_counter_ns
from types import SimpleNamespace

import pytest
import torch

import generate
import refill_check
import refill_run

EOS = 248044


def modules(kernel):
    return tuple(
        importlib.import_module(kernel.__name__ + "." + name)
        for name in ("batch", "drain")
    )


def test_tiers_are_prefixes_of_the_parent(kernel):
    batch, drain = modules(kernel)
    for w in range(17, 65):
        parts, _ = batch._layout(w)
        chain = drain._widths(w)
        assert chain[0] == 2 and chain[-1] < w and sorted(set(chain)) == list(chain)
        for n in chain[1:]:
            smaller, _ = batch._layout(n)
            assert parts[: len(smaller)] == smaller
    assert drain._widths(50) == (2, 7, 13, 26)
    assert drain._widths(64) == (2, 8, 16, 32)
    for width in (None, 2, 16, 65):
        with pytest.raises(ValueError):
            drain._widths(width)


class Slot:
    def __init__(self):
        self.private = object()
        self.position = torch.zeros(1, dtype=torch.long)
        self.state = torch.zeros(2, dtype=torch.long)
        self.values = torch.zeros(2, 128, 4)
        self.length = 0

    def _load(self, key, n):
        self.position.fill_(n)
        self.state[:] = torch.tensor([key, 0])
        self.length = n
        self.values[:, :n].fill_(key)

    def _views(self, cache):
        assert cache is self.private
        yield "state", self.state, None
        yield "kv", self.values[:, : self.length], None


def device(kernel, n, seqs, skip=True):
    batch, drain = modules(kernel)
    head = SimpleNamespace(projected=0)

    def prefill(x):
        key = x[0, 0].item()
        return SimpleNamespace(cache=key, logits=torch.tensor([[[seqs[key][0]]]]))

    runner = SimpleNamespace(
        _prefill=prefill,
        _pick=lambda y, *_: y[:, -1],
        capacity=2048,
        busy=False,
        device=torch.device("cpu"),
        head=head,
    )
    states = [Slot() for _ in range(n)]
    tokens = torch.zeros((n, 1), dtype=torch.long)

    def view(w):
        worker = batch.Batch.__new__(batch.Batch)
        worker.runner = runner
        worker.slots = states[:w]
        worker.width = w
        worker.tokens = tokens[:w]
        if w > 16 and skip:
            worker._live = torch.empty(1, dtype=torch.int64)

        def replay():
            out = []
            for slot, token in zip(worker.slots, worker.tokens, strict=True):
                key, offset = slot.state.tolist()
                assert slot.position.item() == slot.length
                assert seqs[key][min(offset, len(seqs[key]) - 1)] == token.item()
                assert torch.all(slot.values[:, : slot.length] == key)
                slot.values[:, slot.length].fill_(key)
                slot.position.add_(1)
                slot.state[1] += 1
                out.append(seqs[key][min(offset + 1, len(seqs[key]) - 1)])
            worker.current = torch.tensor(out).view(w, 1, 1)

        def score(save):
            if not save:
                head.projected += w
            return worker.current

        worker.graph = SimpleNamespace(replay=replay)
        worker._score = score
        return worker

    parent = view(n)
    parent._tails = tuple(view(w) for w in drain._widths(n))
    return parent


@pytest.mark.parametrize("n", (17, 25, 33, 50, 64))
@pytest.mark.parametrize("skip", (False, True))
def test_disjoint_row_moves_and_reset(kernel, monkeypatch, n, skip):
    import random

    batch, _ = modules(kernel)
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(refill_run.r, "clock", perf_counter_ns)
    rng = random.Random(n)
    seqs = {i: [i] * rng.randrange(0, 8) + [EOS] for i in range(2, 3 * n + 2)}
    # A single straggler, then an almost full first wave and simultaneous EOS.
    seqs[n + 1] = [n + 1] * 35 + [EOS]
    worker = device(kernel, n, seqs, skip)
    for order in (list(seqs), list(reversed(seqs)), list(seqs)):
        xs = [torch.full((1, 1 + key % 6), key) for key in order]
        gold = [seqs[i] for i in order]
        expected, steps = refill_check.plan(n, True, list(map(len, gold)))
        out, raw = worker.generate_queue(xs, 36, output_logits=True)
        assert out == gold == [torch.cat(m).flatten().tolist() for m in raw]
        assert worker.queue_steps == steps
        assert [
            (t["slot"], t["first_step"], t["last_step"]) for t in worker.events
        ] == expected
        previous = n
        assert worker.transitions and worker.transitions[-1][2] == 2
        for step, source, dest, moves in worker.transitions:
            assert step >= expected[-1][1] and source == previous and dest < source
            assert (
                len({m[1] for m in moves}) == len({m[2] for m in moves}) == len(moves)
            )
            for index, old, new in moves:
                assert expected[index][1] <= step < expected[index][2]
                assert 0 <= new < dest <= old < source
            previous = dest
    assert worker.generate_queue(xs, 1)[0] == [s[:1] for s in gold]
    assert worker.transitions == [] and worker.queue_steps == 0


def test_only_valid_columns_are_moved(kernel):
    _, drain = modules(kernel)
    a, b = Slot(), Slot()
    a._load(7, 5)
    b._load(18, 11)
    a.values[:, 4, -1] = -0.0
    mock = SimpleNamespace(slots=[a, b], tokens=torch.tensor([[123], [345]]))
    drain._transfer(mock, 0, 1, verify=True)
    assert b.length == 5 and b.position.item() == a.position.item()
    assert torch.equal(
        a.values[:, :5].view(torch.uint8), b.values[:, :5].view(torch.uint8)
    )
    assert torch.all(b.values[:, 5:11] == 18)
    assert mock.tokens.tolist() == [[123], [123]]
    b.state = b.state.float()
    with pytest.raises(RuntimeError, match="Incompatible"):
        drain._transfer(mock, 0, 1)


def test_compaction_cli():
    for width, refill in ((50, False), (16, True), (65, True)):
        with pytest.raises(ValueError, match="compact-tail"):
            generate.grouped_conditions(
                SimpleNamespace(batch_size=width, refill=refill, compact_tail=True)
            )
    generate.grouped_conditions(
        SimpleNamespace(
            batch_size=50,
            refill=True,
            compact_tail=True,
            capacity=2048,
            rust_experts=True,
            engine="stream",
            dflash=None,
            mtp=None,
        )
    )


@pytest.mark.parametrize("enabled", (False, True))
def test_timing_position_audits(kernel, monkeypatch, enabled):
    import drain_check as audit

    batch, _ = modules(kernel)
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(refill_run.r, "clock", perf_counter_ns)
    n = audit.WIDTH
    questions = list(range(250))
    seqs = {i + 2: [i + 2] * (i % 7) + [EOS] for i in questions}
    seqs[9] = [9] * 31 + [EOS]
    seqs[233] = [233] * 31 + [EOS]
    inputs = [SimpleNamespace(input_ids=torch.tensor([[i + 2]])) for i in questions]
    labels = [
        {"length": len(ids), "output_sha256": refill_run.accuracy.digest(ids)}
        for ids in seqs.values()
    ]
    worker = device(kernel, n, seqs)
    if not enabled:
        worker._tails = ()
    for reverse in (False, True):
        positions = questions[::-1] if reverse else questions
        data = refill_run.timed(worker, inputs, positions, 32, True)
        data["transitions"] = worker.transitions
        schedule = audit.audit_segment(data, labels, "kmmlu", reverse, enabled)
        assert data["screened"] == schedule["positions"]
        assert bool(schedule["transitions"]) == enabled
        assert (data["screened"] < worker.queue_steps * n) == enabled
        for edit in (
            {"screened": data["screened"] + 1},
            {"live_masks": data["live_masks"][:-1]},
            {"transitions": data["transitions"] + [[0, 50, 26, []]]},
            {"transitions": [[0, 50, 26, [[0, 0, 0]]]]},
        ):
            with pytest.raises(ValueError):
                audit.audit_segment(data | edit, labels, "kmmlu", reverse, enabled)


def test_primary_work_estimate_uses_only_lengths():
    import drain_check as audit
    import final_summary as fs

    record = fs.DEST / "reference.json"
    if not record.is_file():
        pytest.skip("Requires original answer lengths")
    labels = audit.ev.read(record)["results"]
    for step, expected in ((0, 28_342), (4, 28_567)):
        count = useful = 0
        for name in refill_check.SPLITS:
            lengths = [labels[i]["length"] for i in refill_check.inputs(name, step)]
            schedule, n = refill_check.plan(audit.WIDTH, True, lengths)
            result = audit.schedule(schedule, n, True)
            count += result["positions"]
            useful += sum(lengths) - len(lengths)
            assert result["positions"] < n * audit.WIDTH
        assert useful == 27139 and count == expected


@pytest.mark.parametrize("striped_source", [False, True])
def test_private_slot_views_are_driven_by_prefix_layout(kernel, striped_source):
    # The independent row borrows Decoder._views but is not itself a
    # Decoder. The source can be a ranked prefix with packed key lanes.
    batch, drain = modules(kernel)

    def slot(value, striped):
        row = batch._Slot.__new__(batch._Slot)
        row.length = 5
        row.position = torch.tensor([row.length])
        buf = SimpleNamespace(
            keys=torch.full((1, 2, 8, 4), value),
            values=torch.full((1, 2, 8, 4), value + 1),
            groups=torch.full((1, 2, 3), value + 2),
            tail=torch.full((1, 3, 4), value + 3),
        )
        if striped:
            buf.striped = True
            buf.read_keys = lambda n: buf.keys[:, :, :n] + 100
        row.prefixes = {0: buf}
        layer = SimpleNamespace(
            keys=None,
            values=None,
            compressed_states={"indexer": None},
            compression_tails={"indexer": None},
        )
        row.private = SimpleNamespace(layers=[layer])
        return row

    src, dst = slot(7, striped_source), slot(0, False)
    dst.length = 1
    dst.position.fill_(1)
    drain._copy_cache(src, dst, verify=True)
    assert dst.length == int(dst.position.item()) == 5
    b = dst.prefixes[0]
    assert (b.keys[:, :, :5] == (107 if striped_source else 7)).all()
    assert (b.keys[:, :, 5:] == 0).all()
    assert (b.values[:, :, :5] == 8).all() and (b.values[:, :, 5:] == 1).all()
    assert (b.groups == 9).all() and (b.tail == 10).all()
