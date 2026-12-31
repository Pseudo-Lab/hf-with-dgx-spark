"""Test both streamed variants and their proof paths without a GPU."""

import itertools
import unittest

import policy
import torch
from streaming import Stream
from test_policy import Fixture, accepted


class Recorder:
    def __init__(self, ids):
        self.ids = ids
        self.allowed = True
        self.parts = []

    def put(self, x):
        assert self.allowed and x.device.type == "cpu"
        if self.ids is not None:
            assert torch.equal(x, self.ids)
            self.ids = None
        else:
            assert list(x.shape) == [1]
            self.parts.append(x.item())

    def end(self):
        assert self.allowed
        self.allowed = False


class Test(unittest.TestCase):
    def test_stream(self):
        ids = torch.arange(17).view(1, 17)
        for n, first, match, enabled in itertools.product(
            (3, 4, 8, 9, 12, 19, 32), (32, 35, 31, 36), (0, 1, 4, 7), (False, True)
        ):
            for stop in sorted({1, 2, 3, n - 1, n, n + 1}):
                answer = [first] + list(range(80, 80 + n - 1))
                if stop <= n:
                    answer[stop - 1] = policy.EOS[int(enabled)]
                expected = answer[:stop]
                controls = Fixture(answer, match)
                sampler = policy.Sampler(controls, controls.state, accepted)
                sampler.enabled = enabled
                proof, logits = sampler(ids, n, False, None, True, None)
                self.assertEqual(proof, expected)
                self.assertEqual([t.item() for t in logits], expected)
                for record in (True, False):
                    runner = Fixture(answer, match)
                    s = Stream(runner, runner.state, accepted)
                    s.enabled = enabled
                    monitor = Recorder(ids) if record else None
                    actual, saved = s(ids, n, False, monitor, not record, None)
                    self.assertEqual(actual, proof)
                    self.assertEqual([t.item() for t in saved], [] if record else proof)
                    if record:
                        self.assertFalse(monitor.allowed)
                        self.assertEqual(monitor.parts, proof)
                    self.assertEqual(
                        (s.first, s.primed, s.deferred),
                        (sampler.first, sampler.primed, sampler.deferred),
                    )
                    for k in ("position", "checked", "drafted", "accepted", "time"):
                        self.assertEqual(getattr(runner, k), getattr(controls, k))

    def test_guards(self):
        s = Stream(None, None, None)
        for args in (
            (2, False, None, True, None),
            (3, True, None, True, None),
            (3, False, None, True, [1]),
            (3, False, None, False, None),
            (3, False, object(), True, None),
        ):
            with self.assertRaises(ValueError):
                s(None, *args)


if __name__ == "__main__":
    unittest.main()
