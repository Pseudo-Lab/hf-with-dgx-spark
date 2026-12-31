"""Reject missing speeds, changed denominators and zero-valued tool rates."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import picom_check as c


class Suites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local = Path(__file__).with_name("picom.json")
        cls.rows = json.loads((local if local.exists() else c.OUT).read_text())["rows"]

    def test_averages(self):
        d = c.analyze(self.rows)
        self.assertEqual(d["bf16"]["mean"], 168.0225)
        self.assertAlmostEqual(d["bf16"]["median"], 121.09)
        self.assertEqual(d["bf16"]["different_lengths_vs_baseline"], 6)
        self.assertEqual(d["bf16"]["wins_vs_baseline"], 14)

    def test_invalid(self):
        for i, j, v in (
            (14, 1, 0),
            (15, 1, 123),
            (2, 1, None),
            (0, 0, float("inf")),
            (2, 2, 3.25),
            (5, 1, 99),
            (2, 0, True),
        ):
            bad = deepcopy(self.rows)
            bad["fp8"][i][j] = v
            with self.assertRaises(ValueError):
                c.analyze(bad)

    def test_count(self):
        bad = deepcopy(self.rows)
        bad["fp4"].pop()
        with self.assertRaises(ValueError):
            c.analyze(bad)


if __name__ == "__main__":
    unittest.main()
