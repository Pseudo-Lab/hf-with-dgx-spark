"""Exercise the four 16-position tiles without requiring any model weights."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

import dash_check as check


@pytest.mark.parametrize("width", [64, 128])
def test_every_commit_and_stop_in_linked_tiles(kernel, width):
    target = importlib.import_module(kernel.__name__ + ".target")
    stream = importlib.import_module(kernel.__name__ + ".stream")

    def apply(state, rows, count):
        assert 1 <= count <= len(rows) == 16
        for r in rows[:count]:
            state.mul_(-1.0625).add_(r)

    values = torch.arange(width, dtype=torch.float32) / 17
    window = SimpleNamespace(commit=apply)
    init = torch.tensor([-1.0, 17.125])
    records = []
    cursor = init.clone()
    for chunk in values.split(16):
        records.extend((cursor.clone(), chunk))
        apply(cursor, chunk, 16)
    proposal = list(range(width - 1))
    seq = init.clone()
    for take in range(1, width + 1):
        state = init.clone()
        seq.mul_(-1.0625).add_(values[take - 1])
        target._settle(window, (state, *records[1:]), take)
        assert torch.equal(state.view(torch.int32), seq.view(torch.int32))
        for stop in (width + 1, 248044, 248046):
            actual = proposal + [501]
            actual[take - 1] = stop
            assert stream.accepted(proposal, actual, False) == take


def test_replayed_head_and_dependencies(kernel):
    stream = importlib.import_module(kernel.__name__ + ".stream")
    runner = stream.Stream.__new__(stream.Stream)
    buffer = torch.empty(8, 1, 3)
    runner.head = SimpleNamespace(select=buffer.copy_)
    z = torch.arange(192, dtype=torch.float32).view(64, 1, 3)
    assert torch.equal(runner._screen(z), z)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 7
    runner.blocks = {16: None, 32: None}
    for options in (
        {},
        {"wide": True, "series": True},
        {"wide": True, "series": True, "double": True},
    ):
        with pytest.raises(ValueError):
            runner.enable_suffix(**options, quad=True)
    runner.blocks[64] = None
    runner.enable_suffix(wide=True, series=True, double=True, quad=True)
    assert runner._quad_suffix
    with pytest.raises(ValueError, match="128-position"):
        runner.enable_suffix(wide=True, series=True, double=True, quad=True, octet=True)
    runner.blocks[128] = None
    runner.enable_suffix(wide=True, series=True, double=True, quad=True, octet=True)
    assert runner._octet_suffix
    for size in [8, 32]:
        runner._rust_screen = size == 32
        runner.head.select = torch.empty(size, 1, 3).copy_
        seq = torch.arange(384, dtype=torch.float32).view(128, 1, 3)
        assert torch.equal(runner._screen(seq), seq)
    runner.enable_suffix(False)
    assert (
        not runner._octet_suffix
        and not runner._quad_suffix
        and not runner._double_suffix
    )


def test_number_series_and_trailing_budget(kernel):
    module = importlib.import_module(kernel.__name__ + ".wide_suffix")
    ids = [
        token
        for j in range(88, 161)
        for token in (300, 400, *(15 + int(d) for d in str(j)), 91, 92, 93, 94)
    ]
    for pos in range(46, len(ids) - 63):
        obj = module.SeriesSuffix()
        obj.extend_again = True
        assert obj.continuation(ids[:pos], 63) == tuple(ids[pos : pos + 15])
        obj.extend = True
        for room, n in ((30, 15), (31, 31), (62, 31), (63, 63), (71, 63)):
            assert obj.continuation(ids[:pos], room) == tuple(ids[pos : pos + n])
    for pos in range(46, len(ids) - 127):
        obj = module.SeriesSuffix()
        obj.extend = obj.extend_again = True
        assert obj.continuation(ids[:pos], 127) == tuple(ids[pos : pos + 63])
        obj.octet = True
        for room, n in ((62, 31), (126, 63), (127, 127), (130, 127)):
            assert obj.continuation(ids[:pos], room) == tuple(ids[pos : pos + n])
    with pytest.raises(ValueError):
        module.counters(ids, 64)


@pytest.mark.parametrize(
    "capacity,room,n", [(63, 64, 63), (63, 63, 1), (31, 64, 1), (63, 95, 63)]
)
def test_63_is_an_optional_proposal(kernel, capacity, room, n):
    calls = []

    def predict(take):
        calls.append(take)
        return torch.tensor(0.9 if len(calls) == 1 else 0.1)

    proposal = SimpleNamespace(
        depth=7,
        last=torch.tensor([[42]]),
        guesses=torch.empty(capacity, 1, dtype=torch.long),
        predict=predict,
    )
    ids = list(range(42, 105))
    chosen, count = kernel.draft.Adaptive.propose(proposal, 32, room, ids)
    assert chosen.shape == (n, 1)
    if n == 63:
        assert count == n and proposal.copied == 62 and calls == [32]
        assert chosen.flatten().tolist() == ids
    else:
        assert proposal.copied == 0 and calls == [32, 0]


def test_record_needs_a_full_previous_31():
    warm = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14]]
    large = [31, 31, 31, 30]
    biggest = [63, 63, 63, 62]
    good = warm + [large, biggest, biggest]
    n = 1 + sum(e[2] + 1 for e in good)
    assert check.events(good, n, n, "quad")["copied_matches"] == 168
    for bad in (
        warm + [biggest],
        warm + [[31, 31, 30, 30], biggest],
        warm + [large, [63, 63, 63, 60]],
    ):
        with pytest.raises(ValueError):
            check.events(bad, 1 + sum(e[2] + 1 for e in bad), n, "quad")
    with pytest.raises(ValueError):
        check.events(good, n, n, "double")
    assert check.order(False, wide=True, series=True, double=True, quad=True) == [
        "double" if k == "A" else "quad" for k in "ABBABAAB"
    ]


@pytest.mark.parametrize(
    "args", [[], ["--mtp-wide"], ["--rust-mtp7", "--capacity", "32768"]]
)
def test_cli_needs_short_mtp(monkeypatch, args):
    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "missing", "--quad-suffix", *args, "prompt"]
    )
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2


@pytest.mark.parametrize("width", [8, 16, 32, 64, 128])
def test_predictor_warmup_has_its_own_cursor(kernel, width):
    # Only 38 synthetic positions are live after single-token and block
    # setup. The final warm-up would address positions -26..37 at width 64.
    live = torch.tensor([38])
    seen = []
    proposal = SimpleNamespace(position=live, width=width)
    keys = torch.zeros(2048, dtype=torch.long)

    def write(n):
        assert proposal.position is not live
        if n:
            where = proposal.position - n + torch.arange(n)
            keys.index_copy_(0, where, torch.full((n,), n))
        seen.append(n)

    proposal.body = write
    kernel.draft.Predictor._warmup(proposal, range(width + 1))
    assert seen == list(range(width + 1))
    assert keys[:width].eq(width).all() and not keys[width:].any()
    assert proposal.position is live and live.item() == 38

    def abort(n):
        raise RuntimeError("aborted dry run")

    proposal.body = abort
    with pytest.raises(RuntimeError, match="aborted dry run"):
        kernel.draft.Predictor._warmup(proposal, [1])
    assert proposal.position is live and live.item() == 38


@pytest.mark.parametrize(
    "room,capacity,confidence,lead,accepted",
    [
        (128, 127, 0.75, 300, True),
        (127, 127, 0.80, 300, False),
        (129, 63, 0.90, 300, False),
        (129, 127, 0.90, 301, False),
        (129, 127, 0.74, 300, False),
        (512, 127, 0.99, 300, True),
    ],
)
def test_127_is_optional(kernel, room, capacity, confidence, lead, accepted):
    calls = []

    def predict(n):
        calls.append(n)
        return torch.tensor(confidence if len(calls) == 1 else 0.1)

    draft = SimpleNamespace(
        depth=7,
        last=torch.tensor([[lead]]),
        guesses=torch.empty(capacity, 1, dtype=torch.long),
        predict=predict,
    )
    ids = tuple(range(300, 427))
    guess, count = kernel.draft.Adaptive.propose(draft, 32, room, ids)
    if accepted:
        assert (
            calls == [32]
            and count == 127
            and draft.copied == 126
            and tuple(guess.flatten().tolist()) == ids
        )
    else:
        assert len(guess) < 8 and draft.copied == 0


def test_127_control_counters_and_history():
    warm = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14]]
    event = [127, 127, 127, 126]
    path = warm + [[31, 31, 31, 30], event, event]
    n = 1 + sum(e[2] + 1 for e in path)
    assert check.events(path, n, n, "octet")["copied_matches"] == 296
    for method in ("panels", "quad", "tiles"):
        with pytest.raises(ValueError):
            check.events(path, n, n, method)
    for invalid in (
        warm + [event],
        warm + [[31, 31, 30, 30], event],
        path[:-1] + [[127, 127, 127, 125]],
    ):
        with pytest.raises(ValueError):
            check.events(invalid, 1 + sum(e[2] + 1 for e in invalid), n, "octet")
    check.panel_capture(["tiled_up", "tiled_down"] * 120, octet=True)
    check.panel_events({"events": path, "wide_projected": 304}, "octet")
    assert check.order(
        False, wide=True, series=True, double=True, quad=True, octet=True
    ) == ["panels" if k == "A" else "octet" for k in "ABBABAAB"]
