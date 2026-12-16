"""Exercise the four 16-position tiles without requiring any model weights."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

import dash_check as check


def test_every_commit_and_stop_in_four_tiles(kernel):
    target = importlib.import_module(kernel.__name__ + ".target")
    stream = importlib.import_module(kernel.__name__ + ".stream")

    def apply(state, rows, count):
        assert 1 <= count <= len(rows) == 16
        for r in rows[:count]:
            state.mul_(-1.0625).add_(r)

    values = torch.arange(64, dtype=torch.float32) / 17
    window = SimpleNamespace(commit=apply)
    init = torch.tensor([-1.0, 17.125])
    records = []
    cursor = init.clone()
    for chunk in values.split(16):
        records.extend((cursor.clone(), chunk))
        apply(cursor, chunk, 16)
    proposal = list(range(63))
    seq = init.clone()
    for take in range(1, 65):
        state = init.clone()
        seq.mul_(-1.0625).add_(values[take - 1])
        target._settle(window, (state, *records[1:]), take)
        assert torch.equal(state.view(torch.int32), seq.view(torch.int32))
        for stop in (100, 248044, 248046):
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
    runner.enable_suffix(False)
    assert not runner._quad_suffix and not runner._double_suffix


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


@pytest.mark.parametrize("width", [8, 16, 32, 64])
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
