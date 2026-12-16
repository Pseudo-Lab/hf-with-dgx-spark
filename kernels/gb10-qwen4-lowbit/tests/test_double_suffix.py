"""Test every split point in an exact 32-position MTP verification."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

import dash_check as check


def test_32_prefixes_eos_and_deferred_state(kernel):
    target = importlib.import_module(kernel.__name__ + ".target")
    stream = importlib.import_module(kernel.__name__ + ".stream")

    def apply(state, rows, count):
        assert 1 <= count <= len(rows) <= 16
        for r in rows[:count]:
            state.mul_(1.125).add_(r)

    window = SimpleNamespace(commit=apply)
    values = torch.arange(32, dtype=torch.float32) / 7
    initial = torch.tensor([0.25])
    middle = initial.clone()
    apply(middle, values[:16], 16)
    proposal = list(range(1, 32))
    for n in range(1, 33):
        expected = initial.clone()
        for r in values[:n]:
            expected.mul_(1.125).add_(r)
        source = initial.clone()
        seal = middle.clone()
        state = (source, values[:16], seal, values[16:])
        target._settle(window, state, n)
        assert torch.equal(source, expected)
        assert torch.equal(seal, middle)
        for stop in (93, 248044, 248046):
            actual = proposal + [54]
            actual[n - 1] = stop
            assert stream.accepted(proposal, actual, False) == n


def test_four_reused_output_tiles_and_options(kernel):
    mod = importlib.import_module(kernel.__name__ + ".stream")
    runner = mod.Stream.__new__(mod.Stream)
    buf = torch.empty(8, 1, 1)
    runner.head = SimpleNamespace(select=buf.copy_)
    x = torch.arange(32, dtype=torch.float32).reshape(32, 1, 1)
    assert torch.equal(runner._screen(x), x)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 7
    runner.blocks = {8: None, 16: None}
    with pytest.raises(ValueError):
        runner.enable_suffix(wide=True, series=True, double=True)
    runner.blocks[32] = None
    for options in (dict(wide=True), dict(wide=False, series=True)):
        with pytest.raises(ValueError):
            runner.enable_suffix(**options, double=True)
    runner.enable_suffix(wide=True, series=True, double=True)
    assert runner._double_suffix
    runner.enable_suffix(wide=True, series=True)
    assert not runner._double_suffix


def test_growth_requires_a_fully_confirmed_block(kernel):
    mod = importlib.import_module(kernel.__name__ + ".wide_suffix")
    seq = [
        token
        for j in range(96, 121)
        for token in (300, 400, *(15 + int(d) for d in str(j)), 91, 92, 431, 240)
    ]
    obj = mod.SeriesSuffix()
    for i in range(46, len(seq) - 31):
        obj.extend = False
        assert obj.continuation(seq[:i], 31) == tuple(seq[i : i + 15])
        obj.extend = True
        assert obj.continuation(seq[:i], 30) == tuple(seq[i : i + 15])
        assert obj.continuation(seq[:i], 31) == tuple(seq[i : i + 31])
    with pytest.raises(ValueError):
        mod.counters(seq, width=30)
    trace = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14], [31, 31, 31, 30]]
    assert check.events(trace, 73, 73, "double")["copied_matches"] == 44
    for bad in (trace[:3] + trace[-1:], trace[:3] + [[15, 15, 14, 14]] + trace[-1:]):
        with pytest.raises(ValueError):
            check.events(bad, sum(e[2] + 1 for e in bad) + 1, 80, "double")
    with pytest.raises(ValueError):
        check.events(trace, 73, 73, "series")
    assert check.order(False, wide=True, series=True, double=True) == [
        "series",
        "double",
        "double",
        "series",
        "double",
        "series",
        "series",
        "double",
    ]


@pytest.mark.parametrize(
    "size,room,length", [(31, 32, 31), (31, 31, 1), (15, 32, 1), (31, 100, 31)]
)
def test_past_end_or_missing_graph_returns_to_mtp(kernel, size, room, length):
    used = []

    def predict(take):
        used.append(take)
        return torch.tensor(0.91 if len(used) == 1 else 0.02)

    predictor = SimpleNamespace(
        depth=7,
        last=torch.tensor([[202]]),
        guesses=torch.empty(size, 1, dtype=torch.long),
        predict=predict,
    )
    ids = list(range(202, 233))
    chosen, count = kernel.draft.Adaptive.propose(predictor, 16, room, ids)
    assert chosen.shape == (length, 1)
    if length == 31:
        assert chosen.flatten().tolist() == ids and used == [16] and count == 31
    else:
        assert predictor.copied == 0 and used == [16, 0]


@pytest.mark.parametrize(
    "flags", [[], ["--mtp-wide"], ["--rust-mtp7", "--capacity", "32768"]]
)
def test_double_stream_options(monkeypatch, flags):
    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "missing", "--double-suffix", *flags, "prompt"]
    )
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2
