"""Propose only with repeated evidence from the current request."""

import importlib
import random
from types import SimpleNamespace

import pytest
import torch


def suffix(kernel):
    return importlib.import_module(kernel.__name__ + ".suffix").Suffix()


def brute(ids, budget):
    def similar(a, b):
        changed = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        return not changed or max(changed) - min(changed) < 2

    seen = []
    for end in range(len(ids) - 7, 7, -1):
        if similar(ids[-8:], ids[end - 8 : end]):
            seen.append(ids[end : end + min(7, budget)])
            if len(seen) == 2:
                result = []
                for a, b in zip(*seen, strict=True):
                    if a != b:
                        break
                    result.append(a)
                return tuple(result) if len(result) >= 4 else ()
    return ()


@pytest.mark.parametrize("room", range(8))
def test_two_prior_continuations_and_budget(kernel, room):
    patterns = [[5, 6, i, 80 + i, 9, 10, 11, 12] for i in range(3)]
    continuation = [25, 26, 27, 28, 29]
    ids = []
    matcher = suffix(kernel)
    for i, prefix in enumerate(patterns):
        ids.extend(prefix)
        value = matcher.continuation(ids, room)
        expected = continuation[:room] if i >= 2 and room >= 4 else []
        assert value == tuple(expected)
        ids.extend(continuation + [100 + i, 200 + i])


def test_no_borrowing_from_other_calls_or_uncertain_prefix(kernel):
    src = list(range(8))
    first = [101, 102, 103, 104, 105, 106, 107]
    second = [101, 102, 103, 114, 115, 116, 117]
    same = src + first + src + first + src
    assert suffix(kernel).continuation(same, 7) == tuple(first)
    assert suffix(kernel).continuation(src, 7) == ()
    assert suffix(kernel).continuation(src + first + src + second + src, 7) == ()
    # Two nonadjacent changes are not a single variable field.
    broken = same.copy()
    broken[-3] = 133
    broken[-7] = 144
    assert suffix(kernel).continuation(broken, 7) == ()


def test_variable_steps_agree_with_naive_scan(kernel):
    rng = random.Random(857)
    seq = []
    for i in range(10):
        seq.extend([300 + i, *range(18), rng.randrange(8), 0])
    for stride in range(1, 9):
        ids = []
        match = suffix(kernel)
        for j in range(0, len(seq), stride):
            ids.extend(seq[j : j + stride])
            room = rng.randrange(1, 8)
            assert match.continuation(ids, room) == brute(ids, room)


def test_repeated_ties_and_index_bound(kernel):
    matcher = suffix(kernel)
    assert matcher.continuation([7] * 1300, 7) == (7,) * 7
    assert len(matcher.buckets) == 2
    assert all(len(q) == 8 for q in matcher.buckets.values())


@pytest.mark.parametrize(
    "p,first,room,uses",
    [
        (0.750001, 50, 6, True),
        (1.0, 51, 6, False),
        (0.749, 50, 6, False),
        (0.9, 50, 5, False),
        (float("nan"), 50, 6, False),
    ],
)
def test_neural_agreement_and_extra_steps(kernel, p, first, room, uses):
    calls = []
    last = torch.empty((1, 1), dtype=torch.long)

    def predict(take):
        calls.append(take)
        last.fill_(first + len(calls) - 1)
        return torch.tensor(p if len(calls) == 1 else 0.1)

    stub = SimpleNamespace(
        depth=7,
        last=last,
        predict=predict,
        guesses=torch.empty((7, 1), dtype=torch.long),
    )
    ids, steps = kernel.draft.Adaptive.propose(stub, 4, room, (50, 60, 61, 62, 63))
    assert calls[0] == 4
    if uses:
        assert ids.flatten().tolist() == [50, 60, 61, 62, 63]
        assert steps == 5 and stub.copied == 4 and calls == [4]
        accept = importlib.import_module(kernel.__name__ + ".stream").accepted
        assert accept(ids.flatten().tolist(), [50, 60, 61, 5, 42, 7], False) == 4
        assert accept(ids.flatten().tolist(), [50, 248044, 61, 5, 42, 7], False) == 2
    else:
        assert (
            stub.copied == 0
            and steps == len(calls)
            and ids.flatten().tolist() == [first]
        )


def test_explicit_adaptive_mode(kernel):
    mod = importlib.import_module(kernel.__name__ + ".stream")
    runner = mod.Stream.__new__(mod.Stream)
    runner.predictor = None
    for bad in (1, True):
        with pytest.raises(ValueError):
            runner.enable_suffix(bad)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 5
    with pytest.raises(ValueError):
        runner.enable_suffix()
    runner.predictor.depth = 7
    runner.enable_suffix()
    assert runner._reuse_suffix
    runner.enable_suffix(False)
    assert not runner._reuse_suffix


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--mtp", "1"],
        ["--mtp-auto"],
        ["--dflash", "draft"],
        ["--rust-mtp7", "--batch-size", "2"],
    ],
)
def test_copy_cli_requires_seven_step_stream(flags, monkeypatch):
    import sys

    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "not-a-model", "--reuse-suffix", *flags, "prompt"]
    )
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2
