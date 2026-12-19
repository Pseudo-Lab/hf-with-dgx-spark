"""Check the model on all legal decisions of small, irregular prefix trees."""

import math
import random
import struct
import unittest

import dflux_decision as d


class Tests(unittest.TestCase):
    def test_end_and_bad_confidence(self):
        for p in d.PRICES:
            for room in range(2, 10):
                self.assertEqual(
                    d.width([1.0] * 7, room, p), 1 + max(k for k in d.KS if k < room)
                )
                self.assertEqual(d.width([0.0] * 7, room, p), 2)
                self.assertEqual(d.width([math.nan] * 7, room, p), 2)
        for args in (([1.0] * 7, 1, 8), ([1.0], 7, 8), ([1.0] * 7, 7, 0)):
            with self.assertRaises(ValueError):
                d.width(*args)

    def test_exact_cost(self):
        rng = random.Random(19203)
        for n in range(3, 14):
            for _ in range(12):
                values = [
                    (
                        [rng.random() for _ in range(7)],
                        rng.randrange(min(7, n - i - 2) + 1),
                    )
                    for i in range(n - 2)
                ]
                ticks = {k: rng.randrange(1, 35) for k in d.KS}

                def enumerate_all(i, n=n, values=values, ticks=ticks):
                    if i == n:
                        return [0]
                    if i == n - 1:
                        return [ticks[1]]
                    return [
                        ticks[k] + v
                        for k in d.KS
                        if i + k < n
                        for v in enumerate_all(i + 1 + min(k, values[i - 1][1]))
                    ]

                times = enumerate_all(1)
                self.assertEqual(d.hindsight(values, ticks), min(times))
                for p in d.PRICES:
                    self.assertIn(d.cost(d.path(values, p), ticks, n), times)

    def test_profile(self):
        n = 77
        rows = [
            [
                d.probe(i, n - 1 - i),
                0,
                struct.pack("<7f", *[0.85] * 7).hex(),
                100 if i < n - 3 else None,
            ]
            for i in range(n - 2)
        ]
        result = d.profile(rows, n)
        self.assertEqual(result["gain_oracle_pct"], 0)
        self.assertEqual(result["best"], 8)
        for field, bad in (
            (0, 4),
            (1, 8),
            (2, "ff" * 28),
            (2, "00" * 20),
            (3, -1),
            (3, None),
        ):
            changed = [row.copy() for row in rows]
            changed[10][field] = bad
            with self.assertRaises((ValueError, RuntimeError)):
                d.profile(changed, n)

    def test_opposite(self):
        profiles = {"code": {"best": 12}, "diary": {"best": 4}}
        self.assertEqual(d.selection(profiles, "diary"), 12)
        self.assertEqual(d.selection(profiles, "code"), 4)


if __name__ == "__main__":
    unittest.main()
