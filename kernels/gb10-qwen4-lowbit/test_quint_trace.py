"""Route permutations and paired event clocks must leave every job in scope."""

import itertools
import unittest
from copy import deepcopy

import quint_trace_check as t


class TestTrace(unittest.TestCase):
    def test_trace(self):
        data = t.read()
        for i in range(40):
            self.assertEqual(
                [
                    (slot, step)
                    for slot, start, n in sorted(t.blocks(i))
                    for step in range(start, start + n)
                ],
                [(slot, step) for slot in range(32) for step in range(511)],
            )
        self.assertEqual(len(data), 5232640)
        for n in t.SIZES:
            tokens = list(range(n))
            self.assertEqual(t.permutation("natural", n), tokens)
            perm = t.permutation("permuted", n)
            self.assertEqual(sorted(perm), tokens)
            self.assertTrue(all(abs(a - b) > 1 for a, b in itertools.pairwise(perm)))

    def test_trial(self):
        index = 37
        speeds = dict(zip(t.NAMES, range(1, 7), strict=True))
        prior = {"input": "in", "projections": ["up", "down"]}
        rows = [
            {
                key: [float(speeds[x]) for x in t.order(index, j, key)]
                for key in t.ORDERS
            }
            for j in range(128)
        ]
        case = {
            "elapsed_ms": rows,
            "calls": {str(n): {k: [n, n] for k in t.NAMES} for n in t.SIZES},
            "routes": t.SHA,
            "reference": "1" * 64,
            "same": dict.fromkeys(t.NAMES, "1" * 64),
            "schedule": t.fingerprint(index),
        }
        row = prior | {"order": t.schedule(index), "windows": case}
        result = t.measured(row, index, prior)
        for k, v in speeds.items():
            for layout in t.ORDERS:
                self.assertAlmostEqual(
                    result["sum_us"][layout][k], 128000 * v / (32 * 511)
                )
        rows[0]["natural"][0] = float("nan")
        with self.assertRaises(ValueError):
            t.measured(row, index, prior)
        rows[0]["natural"][0] = 1.0
        for key, value in (
            ("reference", "2" * 64),
            ("routes", "0" * 64),
            ("calls", {}),
            ("schedule", t.fingerprint(2)),
            ("elapsed_ms", rows[:-1]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                t.measured(row | {"windows": case | {key: value}}, index, prior)
        sample = [deepcopy(result) | {"reference": str(j)} for j in range(40)]
        summary = t.summary(sample)
        self.assertEqual(summary["blocks"], 5120)
        self.assertEqual(summary["timings"]["natural"]["q48_digits"]["ratio"], 0.5)
        self.assertEqual(summary["bf16_per_layout_and_method"], 10716446720)


if __name__ == "__main__":
    unittest.main()
