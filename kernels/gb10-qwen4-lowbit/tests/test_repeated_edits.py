"""Single-request repeated substitutions. The greedy target remains authoritative."""

import importlib
import random
from types import SimpleNamespace

import pytest

import lookup_check as audit


@pytest.fixture
def propose(kernel):
    return importlib.import_module(kernel.__name__ + ".prompt_lookup").EditPromptLookup


@pytest.mark.parametrize(
    "old,new",
    [
        ([90], [91]),
        ([90, 89], [91]),
        ([90], [91, 89]),
        ([90], [91, 90, 91]),
        ([90, 91, 90, 89], [88, 89, 90, 92]),
    ],
)
def test_local_replacement(propose, old, new):
    start = list(range(10, 15))
    middle = list(range(15, 25))
    span = [41, *old, 42, *old, *range(23, 41)]
    prompt = start + old + middle + span
    expected = start + new + middle
    original = list(expected)
    position, hint = propose(prompt).find(expected, 15)
    assert list(hint) == [41, *new, 42, *new, *range(23, 41)][: len(hint)]
    assert len(hint) in (7, 15)
    assert prompt == start + old + middle + span
    assert expected == original
    assert list(hint) == audit.span_check(
        prompt, expected, len(hint), position, 15, wide=True, edit=True
    )


def test_do_not_transfer_or_cross_a_special_token(propose):
    src = [1, 2, 3, 4, 15, 5, 6, 7, 8, 15, 20, 21, 22, 23, 24, 25]
    obj = propose(src)
    for other, first in ((101, 101), (102, 102), (248044, 15), (15, 15)):
        assert obj.find(src[:4] + [other] + src[5:9], 7)[1][0] == first
    assert obj.find(src[:9], 6) is None
    assert obj.find(src[:9], 7)[1] == tuple(src[9:])
    src[3] = 248044
    assert propose(src).find(src[:4] + [200] + src[5:9], 7)[1][0] == 15


@pytest.mark.parametrize("n", [4, 5, 15, 31, 63, 125, 127, 128, 129, 240])
@pytest.mark.parametrize("guard", [True, False])
def test_random_replay(kernel, propose, n, guard):
    if guard:
        propose = importlib.import_module(
            kernel.__name__ + ".prompt_lookup"
        ).GuardedPromptLookup
    rnd = random.Random(741 + n)
    for _ in range(45):

        def segment(low, high):
            return [rnd.randrange(1, 8) for _ in range(rnd.randint(low, high))]

        left = segment(0, 12)
        middle = segment(n, n)
        prev = segment(1, 5)
        new = segment(1, 5)
        tail = segment(0, 8) + prev + segment(7, 130)
        prompt = left + prev + middle + tail
        answer = left + new + middle
        room = rnd.choice((7, 15, 16, 19, 31, 55, 63, 127, 175))
        result = propose(prompt).find(answer, room)
        if result is not None:
            start, hint = result
            assert len(hint) <= room
            replay = audit.span_check(
                prompt,
                answer,
                len(hint),
                start,
                room,
                wide=True,
                edit=True,
                guard=guard,
            )
            assert list(hint) == list(replay)


def test_prefix_correction_still_ends_a_proposal(propose):
    prompt = [1, 2, 3, 4, 15, 5, 6, 7, 8, 15, 20, 21, 22, 23, 24, 25]
    answer = prompt[:4] + [16] + prompt[5:9]
    assert propose(prompt).find(answer, 7)[1][0] == 16
    # The target reverts to the old value on the second occurrence.
    row = {
        "events": [[7, 7, 7, 0], [7, 7, 0, 6]],
        "spans": [[1, 9]],
        "wide_projected": 0,
        "series_blocks": 0,
    }
    audit.events(row, "edit", prompt, answer + [15], 18)
    with pytest.raises(ValueError, match="first mismatch"):
        audit.events(row, "wide", prompt, answer + [15], 18)
    row["events"][1][2] = 1
    with pytest.raises(ValueError, match="first mismatch"):
        audit.events(row, "edit", prompt, answer + [15, 20], 18)


def test_repeat_is_an_explicit_opt_in_and_resets(kernel):
    stream = importlib.import_module(kernel.__name__ + ".stream")
    runner = SimpleNamespace(
        predictor=object.__new__(stream.Adaptive), blocks={16, 32, 64, 128}
    )
    runner.predictor.depth = 7
    supplied = {
        "wide": True,
        "series": True,
        "double": True,
        "quad": True,
        "octet": True,
        "prompt_lookup": True,
    }
    with pytest.raises(ValueError, match="Repeated edits"):
        stream.Stream.enable_suffix(runner, repeat_edits=True, **supplied)
    stream.Stream.enable_suffix(
        runner, repeat_edits=True, prompt_lookup_127=True, **supplied
    )
    assert runner._repeat_edits is True
    assert runner._guard_edits is False
    with pytest.raises(ValueError, match="Guarded"):
        stream.Stream.enable_suffix(
            runner, guard_edits=True, prompt_lookup_127=True, **supplied
        )
    with pytest.raises(ValueError, match="Guarded"):
        stream.Stream.enable_suffix(
            runner, guard_edits=1, repeat_edits=True, prompt_lookup_127=True, **supplied
        )
    stream.Stream.enable_suffix(
        runner, guard_edits=True, repeat_edits=True, prompt_lookup_127=True, **supplied
    )
    assert runner._guard_edits is True
    stream.Stream.enable_suffix(runner, False)
    assert runner._repeat_edits is False
    assert runner._guard_edits is False


@pytest.mark.parametrize("old", [[101], [101, 102], [101, 102, 103, 104]])
@pytest.mark.parametrize("retain", [True, False])
def test_retained_value_stops_a_later_proposal(kernel, propose, old, retain):
    guarded = importlib.import_module(
        kernel.__name__ + ".prompt_lookup"
    ).GuardedPromptLookup
    prefix = list(range(10, 18))
    # Only a complete retained sequence counts. The other branch keeps a proper prefix.
    middle = [*range(20, 26), *(old if retain else old[:-1]), *range(30, 35)]
    prompt = prefix + old + middle + old + list(range(41, 64))
    answer = prefix + [122] + middle
    assert propose(prompt).find(answer, 15)[1][0] == 122
    start, hint = guarded(prompt).find(answer, 15)
    assert hint[0] == (101 if retain else 122)
    assert list(hint) == audit.span_check(
        prompt, answer, len(hint), start, 15, wide=True, edit=True, guard=True
    )


def test_guarded_workload_and_order():
    assert list(audit.workload(guards=True)) == list(audit.GUARDED)
    with pytest.raises(ValueError, match="single lookup suite"):
        audit.workload(guards=True, repeats=True)
    assert (
        audit.schedule(guards=True)
        == ("wide", "edit", "guard", "guard", "edit", "wide") * 2
    )
