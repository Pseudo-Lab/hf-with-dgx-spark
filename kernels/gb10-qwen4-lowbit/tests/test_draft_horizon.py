from types import SimpleNamespace

import pytest
import torch

import draft_horizon as audit
from draft_horizon_run import longer


@pytest.mark.parametrize("room", range(2, 18))
@pytest.mark.parametrize("threshold", (0.75, 0.98))
def test_room_before_fifteen(kernel, room, threshold):
    p = SimpleNamespace(
        depth=7,
        width=16,
        last=torch.zeros(1, dtype=torch.long),
        guesses=torch.zeros(15, 1, dtype=torch.long),
    )
    calls = []

    def predict(take):
        calls.append(take)
        p.last.fill_(len(calls))
        return torch.tensor(1.0)

    p.predict = predict
    guess, n = longer(kernel.draft.branch, threshold)(p, 5, room)
    assert n == (15 if room >= 16 else min(room - 1, 7))
    assert calls == [5] + [0] * (n - 1)
    assert guess.flatten().tolist() == list(range(1, n + 1))


@pytest.mark.parametrize(
    "probability,count", [(0.74, 7), (0.75, 15), (0.4, 7), (float("nan"), 7)]
)
def test_extension_at_seventh_step(kernel, probability, count):
    p = SimpleNamespace(
        depth=7,
        width=16,
        last=torch.zeros(1, dtype=torch.long),
        guesses=torch.zeros(15, 1, dtype=torch.long),
    )

    def predict(take):
        p.last += 1
        return torch.tensor(probability if p.last.item() == 7 else 1.0)

    p.predict = predict
    guess, n = longer(kernel.draft.branch, 0.75)(p, 2, 16)
    assert n == count and int(p.last.item()) == n
    expected = 6 if not probability >= 0.45 else n
    assert len(guess) == expected


def test_event_budget():
    audit.coverage([(7, 7, 7)] * 15 + [(6, 6, 6)], "A")
    audit.coverage([(15, 15, 15)] * 7 + [(7, 7, 7), (6, 6, 6)], "B")
    for invalid in (
        [(15, 15, 15)] * 7 + [(7, 7, 7), (6, 6, 6)],
        [(7, 7, 7)] * 16,
        [(7, 7, 7)] * 15,
        [(1, 2, 1)],
        [(7, 5, 2)],
    ):
        with pytest.raises(ValueError):
            audit.coverage(invalid, "A")
