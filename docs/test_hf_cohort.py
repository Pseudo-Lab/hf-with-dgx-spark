"""Guard both the per-slot controls and the shared MTP workloads."""

import unittest
from copy import deepcopy

from check_hf_cohort import spec
from test_hf_scan import eager, record


class Records(unittest.TestCase):
    def test_controls(self):
        suite = spec()
        rows = record(suite)
        self.assertEqual(len(suite.normalize(rows)), 48)
        self.assertEqual(len(suite.stable(eager(suite))), 48)
        for tag in suite.lengths:
            if not tag.endswith("_shared"):
                name = suite.focus + "." + tag
                self.assertEqual(
                    suite.params[name + "_shared"],
                    dict(suite.params[name], shared=True),
                )
        bad = deepcopy(rows)
        extra = next(r for r in bad if r["workload"] == "up_repeat8_shared")
        extra["params"]["routes"] = 64
        with self.assertRaises(ValueError):
            suite.normalize(bad)
        for k, value in (("slots", 1), ("shared", False), ("bits", 4), ("k", 2048)):
            bad = deepcopy(rows)
            next(r for r in bad if r["workload"] == "o4_shared")["params"][k] = value
            with self.assertRaises(ValueError):
                suite.normalize(bad)
        with self.assertRaises(ValueError):
            suite.normalize([r for r in rows if r["workload"] != "down8"])


if __name__ == "__main__":
    unittest.main()
