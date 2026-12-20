"""Check the expert coverage and mirrored clock reduction independently."""

import unittest
from collections import Counter
from copy import deepcopy

import quint_hot_check as c
import itertools


class TestHot(unittest.TestCase):
    def test_visits(self):
        for i in range(40):
            plan = c.schedule(i)
            self.assertEqual(sorted(r for r, _ in plan), list(c.RUNS))
            for r, order in plan:
                rows = c.indices(i, r)
                self.assertEqual(sorted(order), sorted(c.NAMES))
                self.assertTrue(all(len(row) == 128 for row in rows))
                flat = [k for row in rows for k in row]
                self.assertEqual(Counter(flat), dict.fromkeys(range(32), max(4, r)))
                self.assertTrue(
                    all(
                        (a != b) == (j % r == 0)
                        for j, (a, b) in enumerate(itertools.pairwise(flat), 1)
                    )
                )
        for bad in (True, 0, 3, 5, 129, 1.0):
            with self.assertRaises(ValueError):
                c.indices(0, bad)

    def case(self, i, r, order):
        return {
            "schedule": c.ev.fingerprint(c.indices(i, r)),
            "output": dict.fromkeys(c.NAMES, "f" * 64),
            "calls": {n: [128, 128] for n in c.NAMES},
            "elapsed_ms": [
                [
                    [256.0 if n == "q48" else 128.0 for n in c.mirror(order, j + p)]
                    for j in range(c.trials(r))
                ]
                for p in range(c.batches(r))
            ],
        }

    def test_times(self):
        layers = []
        for i in range(40):
            layer = {}
            for r, order in c.schedule(i):
                case = self.case(i, r, order)
                got = c.times(case, i, r, order, "f" * 64)
                self.assertEqual(got, {"q48": 2000.0, "q48_digits": 1000.0})
                layer[str(r)] = got
            layers.append(layer)
        for r, s in c.summary(layers).items():
            self.assertEqual(s["speed"], 2.0)
            self.assertEqual(s["wins"], 40)
            self.assertEqual(
                s["bf16_values_per_mode"], 40 * 128 * 8 * 2048 * c.batches(int(r))
            )

    def test_tamper(self):
        i, r = 15, 32
        order = c.NAMES
        case = self.case(i, r, order)
        for changes in (
            {"output": {}},
            {"calls": {"q48": [128, 128]}},
            {"schedule": "a" * 64},
            {"elapsed_ms": case["elapsed_ms"][1:]},
        ):
            with self.assertRaises(ValueError):
                c.times(case | changes, i, r, order, "f" * 64)
        for invalid in (0, -1.0, float("nan"), False, True):
            d = deepcopy(case)
            d["elapsed_ms"][-1][-1][-1] = invalid
            with self.assertRaises(ValueError):
                c.times(d, i, r, order, "f" * 64)


if __name__ == "__main__":
    unittest.main()
