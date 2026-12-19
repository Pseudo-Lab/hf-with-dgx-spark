"""One target correction or bonus, with a single pair of alternatives at the end."""

from importlib import import_module

import pytest


@pytest.mark.parametrize("depth", range(1, 7))
@pytest.mark.parametrize("fixed", [True, False])
def test_leaf_decisions(kernel, depth, fixed):
    mod = import_module(kernel.__name__ + ".leaves")
    guesses = list(range(1, depth + 1)) + [500]
    for k in range(depth):
        for token in (500, 700, 248044, 248046, guesses[k]):
            picks = guesses[:-1] + [600, 601]
            picks[k] = token
            n, last, other = mod.decide(guesses, picks, fixed)
            if token == guesses[k]:
                assert (n, last, other) == (depth + 1, depth + 1, False)
            elif k == depth - 1 and token == 500:
                assert (n, last, other) == (depth + 1, depth + 2, True)
            else:
                assert (n, last, other) == (k + 1, k + 1, False)
    for eos in (248044, 248046):
        guesses[-1] = eos
        picks = guesses[:-2] + [eos, 500, 600]
        assert mod.decide(guesses, picks, fixed) == (
            (depth + 1, depth + 2, True) if fixed else (depth, depth, False)
        )
        guesses[-2] = eos
        guesses[-1] = 700
        assert mod.decide(guesses, picks, fixed) == (
            (depth + 1, depth + 1, False) if fixed else (depth, depth, False)
        )


def test_rejected_leaves(kernel):
    mod = import_module(kernel.__name__ + ".leaves")
    mod.validate((1, 3, 6))
    for invalid in (None, (), True, (True,), [2], (0,), (1, 1), (7,), (-1,), (1.0,)):
        with pytest.raises(ValueError):
            mod.validate(invalid)
    for guesses, picks in (
        ([], [1]),
        ([3], [1, 2]),
        ([3, 4], [1, 2]),
        ([3] * 8, [1] * 9),
    ):
        with pytest.raises(ValueError):
            mod.decide(guesses, picks, False)
    for stem in (True, -1, 2, 6, 7):
        with pytest.raises(ValueError):
            mod.target.Block(None, 3, (), _stem=stem)
