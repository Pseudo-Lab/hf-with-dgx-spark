"""Guard the paired math lengths against unpaired rows and censoring mistakes."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import math_lengths as stats


class MathLengths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = stats.q.collect()
        cls.cases = ds["cases"]
        cls.rows = {v["key"]: v["rows"] for v in ds["runs"]}
        cls.by_name = {k: stats.pairs(cls.cases, v) for k, v in cls.rows.items()}

    def test_pairing(self):
        paired = stats.pairs(self.cases[::-1], self.rows["ref"][::-1])
        self.assertEqual(paired, self.by_name["ref"])
        with self.assertRaises(ValueError):
            stats.pairs(self.cases[:-1], self.rows["ref"][:-1])
        cases = copy.deepcopy(self.cases)
        cases[-1][2] = next(
            v[2] for v in cases if v[0] == cases[-1][0] and v[2] != cases[-1][2]
        )
        with self.assertRaises(ValueError):
            stats.pairs(cases, self.rows["ref"])

    def test_termination(self):
        for right, size in ((0, 383), (1, 384), (0, 385)):
            altered = copy.deepcopy(self.rows["ref"])
            altered[-1][2:] = [right, size, 0]
            with self.assertRaises(ValueError):
                stats.pairs(self.cases, altered)

    def test_by_answer(self):
        sample, _ = stats.compare(self.by_name["ref"], self.by_name["cross1282"])
        both = sample["lengths"]["both"]
        self.assertEqual((both["answers"], both["a"], both["b"]), (164, 18367, 15698))
        self.assertEqual(
            sample["bilingual"], {"both": 67, "lost": 7, "gained": 7, "neither": 19}
        )
        for grouping in [sample["lengths"], *sample["language"].values()]:
            for key in (
                "answers",
                "a",
                "b",
                "delta",
                "shorter",
                "longer",
                "a_capped",
                "b_capped",
            ):
                self.assertEqual(
                    grouping["all"][key],
                    sum(grouping[k][key] for _, _, k in stats.LABELS),
                )
            self.assertEqual(
                grouping["both"]["a_capped"] + grouping["both"]["b_capped"], 0
            )

    def test_all_methods(self):
        shared = stats.common(self.by_name)
        self.assertEqual(shared["answers"], 131)
        self.assertEqual(shared["tokens"]["ref"], 13595)
        self.assertEqual(shared["tokens"]["cross1282"], 11790)

    def test_resample_problems(self):
        # Each translation changes in the opposite direction. Problem sums
        # are equal. Sampling the two languages separately would widen this.
        src = {j: [(1, 10, 1), (1, 30, 1)] for j in range(stats.N)}
        alt = {j: [(1, 30, 1), (1, 10, 1)] for j in range(stats.N)}
        _, cols = stats.compare(src, alt)
        with patch.object(stats, "DRAWS", 83):
            radius, bands = stats.bootstrap(cols)
        self.assertEqual(radius, 0)
        self.assertEqual(bands["both"]["simultaneous_pct"], [0, 0])

    def test_total_rate(self):
        # Average of per-answer length ratios would give +25% here.
        a, b = [100, 200] * 50, [200, 100] * 50
        self.assertEqual(stats.effect(sum(a), sum(b)), 0)
        with self.assertRaises(ValueError):
            stats.effect(0, 100)


if __name__ == "__main__":
    unittest.main()
