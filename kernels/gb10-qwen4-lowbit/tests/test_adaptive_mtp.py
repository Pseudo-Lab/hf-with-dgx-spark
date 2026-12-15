"""Exercise proposal confidence boundaries, reuse, tail lengths and timing accounting."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerated
import greedy_check


def test_budget(kernel):
    advance = kernel.draft.branch
    for size in range(1, 6):
        assert advance(1.0, size, size) == size
        assert advance(0.35, size, size) == size
        assert advance(0.349999, size, size) == max(1, size - 1)
        assert advance(float("nan"), size, size) == max(1, size - 1)
        if size < 5:
            assert advance(0.8, size, 5) is None
            assert advance(0.79999, size, 5) == size
    for n, budget in [(0, 4), (1, 0), (3, 2), (5, 6)]:
        with pytest.raises(ValueError):
            advance(1.0, n, budget)
    for depth, auto in [(1, True), (4, False), (5, False), (True, False), (5, 1)]:
        with pytest.raises(ValueError):
            kernel.load_mtp(None, depth=depth, adaptive=auto)


@pytest.mark.parametrize(
    "scores,room,expected",
    [
        ([1.0] * 5, 20, 5),
        ([1.0] * 4, 5, 4),
        ([0.01], 4, 1),
        ([0.99, 0.25], 4, 1),
        ([0.96, 0.85, 0.9], 11, 3),
        ([1.0], 2, 1),
    ],
)
def test_draft_tail(kernel, scores, room, expected):
    inputs = []
    last = torch.zeros((1, 1), dtype=torch.long)

    def predict(take):
        inputs.append(take)
        last.fill_(100 + len(inputs))
        return torch.tensor(scores[len(inputs) - 1])

    stub = SimpleNamespace(
        depth=5,
        predict=predict,
        last=last,
        guesses=torch.empty((5, 1), dtype=torch.long),
    )
    ids, count = kernel.draft.Adaptive.propose(stub, 4, room)
    assert count == len(scores)
    assert inputs == [4] + [0] * (count - 1)
    assert ids.flatten().tolist() == list(range(101, 101 + expected))
    with pytest.raises(ValueError):
        kernel.draft.Adaptive.propose(stub, 1, 1)


def test_actual_proposals():
    runner = SimpleNamespace(
        checked=[4, 1, 2, 1], drafted=[4, 2, 3, 1], accepted=[3, 1, 0, 1]
    )
    row = accelerated.coverage(runner, 5, 11)
    row.update(output_tokens=11, projected=13)
    stats = greedy_check.coverage([row], 5, True)
    assert stats["blocks"] == 4 and stats["accepted"] == 5
    assert stats["verified_proposals"] == 8
    assert stats["proposals"] == 10
    for bad in (
        [],
        [[4, 4, 1], [1, 3, 2], [2, 3, 1]],
        [[4, 4, 1], [1, 2, 2], [2, 1, 1]],
        [[4, 4, 1], [1, 1, 1], [1, 1, 1], [2, 3, 1]],
    ):
        with pytest.raises(ValueError):
            greedy_check.coverage([dict(row, drafted=bad)], 5, True)
    del row["drafted"]
    with pytest.raises(ValueError):
        greedy_check.coverage([row], 5, True)
