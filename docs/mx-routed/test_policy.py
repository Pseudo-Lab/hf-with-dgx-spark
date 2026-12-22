"""Additional CPU PyTorch checks for the one-token deferral and the shifted draft state."""

import itertools
import unittest
from types import SimpleNamespace

import policy
import torch

EOS = policy.EOS[0]


def accepted(proposed, target, fixed):
    if fixed or len(proposed) + 1 != len(target):
        raise ValueError("Expected a greedy block with a bonus")
    n = 1
    for a, b in zip(proposed, target[:-1], strict=True):
        if b in policy.EOS or a != b:
            break
        n += 1
    return n


class Fixture:
    """A target that never accepts an unexpected draft or missing cached position."""

    def __init__(self, answer, match):
        self.target = answer
        self.match = match
        self.h = torch.zeros(1, 8, 8192)
        self.tokens = torch.zeros(1, 8, dtype=torch.long)
        self.state = torch.zeros(1, 1, 8192)
        self.predictor = self
        self.position = 0
        self.blocks = {i: self for i in range(2, 9)}
        self.time = 0
        self.control = None

    def _inputs(self, ids):
        return SimpleNamespace(
            logits=torch.tensor(self.target[:1]).view(1, 1, 1), cache=0
        ), torch.full((1, 1, 8192), 101)

    def _pick(self, logits, fixed, forced):
        return logits.view(-1, 1)

    def _load(self, cache, length):
        assert cache == 0 and length == 17
        self.position = 1

    def _step(self, token):
        assert token.item() == self.target[self.position - 1]
        self.position += 1
        self.state.fill_(100 + self.position)
        return torch.tensor([[[self.target[self.position - 1]]]])

    def prime(self, hidden, ids):
        self.h[:, :1].copy_(hidden)

    def propose(self, take, room, continuation):
        assert 1 <= take <= 8 and not continuation
        assert (
            self.tokens[0, :take].tolist()
            == self.target[self.position - take : self.position]
        )
        assert self.h[0, :take, 0].tolist() == list(
            range(101 + self.position - take, 101 + self.position)
        )
        n = min(7, room - 1)
        values = [
            self.target[self.position + i] if i < self.match else -1 for i in range(n)
        ]
        self.time += 1
        return torch.tensor(values).view(n, 1), n

    def verify(self, token, guess):
        assert token.item() == self.target[self.position - 1]
        n = len(guess) + 1
        self.features = (
            torch.arange(101 + self.position, 101 + self.position + n)
            .view(n, 1)
            .expand(n, 8192)
        )
        return torch.tensor(self.target[self.position : self.position + n]).view(
            n, 1, 1
        )

    def commit(self, runner, take):
        assert self is runner
        self.position += take

    def remember(self, features, picks, n):
        self.tokens[:, :n].copy_(picks[:n].view(1, n))
        self.h[:, :n].copy_(features[:n])


class Cases(unittest.TestCase):
    def test_boundaries(self):
        ids = torch.arange(17).view(1, 17)
        for limit, first, match, enabled in itertools.product(
            (3, 4, 8, 9, 12, 19, 32), (32, 35, 31, 36), (0, 1, 4, 7), (False, True)
        ):
            for stop in sorted({1, 2, 3, limit - 1, limit, limit + 1}):
                answer = [first] + list(range(80, 80 + limit - 1))
                if stop <= limit:
                    answer[stop - 1] = EOS
                expected = answer[:stop]
                runner = Fixture(answer, match)
                sample = policy.Sampler(runner, runner.state, accepted)
                sample.enabled = enabled
                result, logits = sample(ids, limit, False, None, True, None)
                with self.subTest(
                    first=first, limit=limit, match=match, stop=stop, enabled=enabled
                ):
                    self.assertEqual(result, expected)
                    self.assertEqual([item.item() for item in logits], expected)
                    self.assertEqual(
                        runner.position, len(result) if len(result) > 1 else 0
                    )
                    self.assertEqual(
                        sample.deferred, enabled and 32 <= first <= 35 and stop > 1
                    )
                    self.assertEqual(
                        sample.primed, stop > 1 and not (sample.deferred and stop == 2)
                    )
                    if sample.deferred and stop == 2:
                        self.assertEqual(runner.time, 0)
                        self.assertEqual(runner.checked, [])


if __name__ == "__main__":
    unittest.main()
