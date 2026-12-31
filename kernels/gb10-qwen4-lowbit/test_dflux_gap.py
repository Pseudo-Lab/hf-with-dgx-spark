"""Protect block attribution, repeated tags and paired prompt swaps."""

import copy
import unittest

import dflux_gap as gap
from test_expert_gap import panel


class Attribution(unittest.TestCase):
    def test_both_orders(self):
        x = {
            "requests": 48,
            "decode_tokens": 24528,
            "rounds": 12000,
            "ms_per_round": 20,
        }
        y = dict(x, rounds=10000, ms_per_round=23)
        r = gap.allocation(x, y)
        self.assertEqual(r, {"blocks_ms": -43000, "step_ms": 33000, "total_ms": -10000})
        self.assertEqual(gap.allocation(y, x), {k: -v for k, v in r.items()})
        with self.assertRaises(ValueError):
            gap.allocation(x, dict(y, requests=24))

    def test_constant(self):
        p = panel()
        a = p["round_trip"]
        r = gap.analyze(a, a, p["hibana"])
        self.assertEqual(r["shuffle"]["extreme"], 4096)
        self.assertAlmostEqual(r["difference_ms"], 0)

    def test_all_faster(self):
        p = panel()
        a = p["round_trip"]
        b = copy.deepcopy(a)
        for row in b:
            row["total_ms"] -= 1
        r = gap.sensitivity(a, b)
        self.assertEqual(r["extreme"], 2)
        self.assertEqual(r["ns_by_prompt"], [-4_000_000] * 12)
        for row in (b[3], b[27]):
            row["output_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            gap.analyze(a, b, p["hibana"])


if __name__ == "__main__":
    unittest.main()
