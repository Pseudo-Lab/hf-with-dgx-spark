"""Negative controls and checks for clustered Gezel statistics."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gezel_trials as g


class TrialStatistics(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(g.exact([]), 1)
        self.assertEqual(g.exact([1, -1, 0]), 1)
        self.assertEqual(g.exact([1, 1, 2, 0]), 0.25)
        self.assertEqual(g.exact([1, 1, -2, 0]), 1)

    def test_three_trials_one_scenario(self):
        d = g.ev.read(g.FOLDER / "scenario-totals.json")
        base = d["arms"]["q4"]
        m = g.metrics(base)
        self.assertEqual(m["passes"], 125)
        self.assertEqual(m["elapsed_ms"], 18547388)
        self.assertAlmostEqual(m["success_per_hour"], 24.26217643)
        # Identical arms retain the same repeats and failures at every draw.
        compare = g.contrast(base, base)
        self.assertEqual(compare["rate_interval"], [1, 1])
        self.assertEqual(compare["rate"], 1)
        self.assertEqual(compare["pass_p"], 1)

    def test_failures_are_time(self):
        x = [1, 3000, 120, 18000, 10, 20, 50, None]
        y = [0, 9000, 320, 29000, 20, 50, 40, None]
        self.assertEqual(g.metrics([x, y])["success_per_hour"], 300)
        self.assertEqual(g.metrics([x, y])["trials"], 6)

    def test_schema(self):
        original = g.ev.read(g.FOLDER / "scenario-totals.json")
        self.assertEqual(g.ev.fingerprint(original), g.LOCK)
        for i, val in ((0, 4), (1, 0), (2, True), (4, 10**12), (7, -1)):
            d = copy.deepcopy(original)
            d["arms"]["q4"][0][i] = val
            with self.assertRaises(ValueError):
                g.statistics(d)
        d = copy.deepcopy(original)
        d["suite"].pop()
        with self.assertRaises(ValueError):
            g.statistics(d)

    def test_changed_source(self):
        with TemporaryDirectory() as td:
            name = "paired-analysis.json"
            (Path(td) / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                g.pinned(Path(td), name)


if __name__ == "__main__":
    unittest.main()
