"""Check the paired reducer and the independent import of a public result."""

import unittest
from copy import deepcopy

import strata_check as s


class Public(unittest.TestCase):
    def setUp(self):
        self.data, self.summary = s.verify()

    def test_recompute(self):
        for name, want in zip(
            s.NAMES, ((102.44, 108.11, 5.53), (96.02, 101.33, 5.43)), strict=True
        ):
            panel = self.summary["prompts"][name]
            a, b = (panel["median"][k] for k in "AB")
            self.assertEqual(
                tuple(round(x, 2) for x in (a, b, panel["median_gain_pct"])), want
            )

    def test_not_ratio_of_separate_medians(self):
        result = s.paired(s.PATTERN, [[v] for v in (6, 2, 2, 2, 8, 4, 12, 12)])
        self.assertEqual(result["gain_pct"], [200.0, 0.0, 100.0, 0.0])
        self.assertNotAlmostEqual(result["ratio_pct"], result["median_gain_pct"])

    def test_reject(self):
        edits = (
            lambda d: d["prompts"].reverse(),
            lambda d: d["pairs"][2][1].pop(),
            lambda d: d["pairs"][1][1][0].__setitem__(0, False),
            lambda d: d["pairs"][1][2][0].__setitem__(1, 300),
            lambda d: d["pairs"][0].__setitem__(0, "B"),
            lambda d: d["pairs"].pop(),
        )
        for fn in edits:
            changed = deepcopy(self.data)
            fn(changed)
            with self.assertRaises(ValueError):
                s.compute(changed)
        with self.assertRaises(ValueError):
            s.parse(s.CHANGE, "")
        with self.assertRaises(ValueError):
            s.parse("| A | 223 1/2 | 203 3/2 |", "")


if __name__ == "__main__":
    unittest.main()
