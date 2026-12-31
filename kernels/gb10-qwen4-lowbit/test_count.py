"""Reject scheduling drift, false caps, stale quality and missing hashes."""

import unittest
from collections import Counter
from itertools import pairwise

import count_check as q


class TestLimits(unittest.TestCase):
    def test_order(self):
        self.assertTrue(all(sorted(r) == list(range(4)) for r in q.ORDER))
        self.assertTrue(
            all(sorted(c) == list(range(4)) for c in zip(*q.ORDER, strict=True))
        )
        edges = Counter(pair for row in q.ORDER for pair in pairwise(row))
        self.assertEqual(set(edges.values()), {1})
        self.assertEqual(len(edges), 12)
        for mode in q.BASE:
            keys = q.cases(mode)
            self.assertEqual(len(q.sequence(mode)), len(keys) * 16)
            self.assertEqual(q.config(mode)["draft"]["cycle_width"], 1024)

    def test_lines(self):
        for k in q.src.TASKS:
            expected = list(map(q.ev.fingerprint, q.src.expected(k)))
            self.assertEqual(len(expected), q.src.SHAPES[k][0])
            self.assertTrue(q.src.grade(k, expected)["exact"])
            for wrong in (expected[:-1], expected[::-1], expected + expected[:1]):
                self.assertFalse(q.src.grade(k, wrong)["exact"])
            with self.assertRaises(ValueError):
                q.src.grade(k, ["fake"])

    def test_cuts(self):
        sched = {
            "history": [[511, 511, 69, 510], [7, 7, 1, 0]],
            "cycles": [0],
            "groups": [[0, 29, 8]],
            "paired": [],
        }
        route = {"schedule": sched, "direct": [70], "cuts": [[1, 1024, 512]]}

        def check(x, arm="hint", k="assign"):
            return q.dispatch(k, arm, x, 73, 29)

        self.assertEqual(check(route)["wasted"], 448)
        for bad in (
            {"direct": []},
            {"cuts": [[1, 1024, 256]]},
            {"cuts": [[2, 1024, 512]]},
            {"cuts": [[1, 1024, 512]] * 2},
            {"cuts": [[1, 513, 512]]},
        ):
            with self.assertRaises(ValueError):
                check(route | bad)
        for arm in ("256", "512", "1024"):
            with self.assertRaises(ValueError):
                check(route, arm)
        with self.assertRaises(ValueError):
            check(route, k="words")

    def test_groups(self):
        widths = [32, 32, 64, 64, 128, 256, 512, 1024]
        d = {
            "graphs": [*range(17), 32, 64, 128, 256, 512, 1024],
            "panels": 8,
            "ahead": 0,
            "preflight": [
                {
                    "width": w,
                    "commits": w,
                    "reference_steps": 1024 if not i else 0,
                    "forwards": 3,
                    "snapshot_bytes": w * q.ev.V * 2,
                }
                for i, w in enumerate(widths)
            ],
        }
        q.capture(d, "w3")
        for bad in (
            {"panels": 7},
            {"ahead": 8},
            {"graphs": d["graphs"][:-1]},
            {"preflight": d["preflight"][:-1]},
        ):
            with self.assertRaises(ValueError):
                q.capture(d | bad, "w3")


if __name__ == "__main__":
    unittest.main()
