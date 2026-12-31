"""Exercise malformed job tables, timing order and graph coverage offline."""

import unittest
from collections import Counter
from copy import deepcopy

import tile_profile_check as check


def sparse():
    rows = [[-1] * 33 for _ in range(256)]
    for j in range(8):
        rows[j] = [j, *range(j, 256, 8)]
    return rows


class TileProfile(unittest.TestCase):
    def test_coverage(self):
        dense = [[j, j, *([-1] * 31)] for j in range(256)]
        hit = check.histogram(dense)
        self.assertEqual(hit[1], 256)
        lanes = check.histogram(sparse())
        self.assertEqual(lanes[0], 248)
        self.assertEqual(lanes[32], 8)
        d = [{"plan": "e" * 64, "histogram": lanes}] * 40
        self.assertEqual(check.distribution(d)["multi_fragment"], 320)
        with self.assertRaises(ValueError):
            check.distribution(d[:-1])
        for i, k, val in (
            (0, 1, 1),
            (1, 0, 0),
            (0, 2, -1),
            (255, 32, 0),
            (3, 32, 256),
            (0, 2, 6),
            (18, 0, False),
        ):
            raw = sparse()
            raw[i][k] = val
            with self.assertRaises(ValueError):
                check.histogram(raw)

    def test_sweep(self):
        for start in check.STARTS:
            for side in range(2):
                order = check.order(start, side)
                count = len(check.VARIANTS)
                for j in range(count):
                    self.assertEqual(Counter(order[j::count]), Counter(check.VARIANTS))
                d = {
                    "order": order,
                    "ns": [1000000] * len(order),
                    "results": dict.fromkeys(check.VARIANTS, "e" * 64),
                    "expected": "e" * 64,
                }
                self.assertEqual(
                    check.trial(d, start, side), dict.fromkeys(check.VARIANTS, 1.0)
                )
                for key, pos, n in (
                    ("ns", 49, 0),
                    ("order", 12, order[13]),
                    ("results", "c2", "f" * 64),
                ):
                    x = deepcopy(d)
                    x[key][pos] = n
                    with self.assertRaises(ValueError):
                        check.trial(x, start, side)

    def test_summary(self):
        calls = 40 * check.STEPS
        d = {
            "by_name": {
                "w3_tiles_up": [calls, 15],
                "w3_tiles_down": [calls, 5],
                "other_kernel": [2, 20],
            },
            "calls": 2 * calls + 2,
            "kernel_ns": 40,
        }
        self.assertEqual(check.kernels(d)["up"], 0.375)
        for field in ("calls", "kernel_ns"):
            with self.assertRaises(ValueError):
                check.kernels({**d, field: d[field] + 1})
        d["by_name"]["w3_tiles_up"][0] -= 1
        d["calls"] -= 1
        with self.assertRaises(ValueError):
            check.kernels(d)


if __name__ == "__main__":
    unittest.main()
