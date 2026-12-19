"""Reject mutations of the grouped inputs, scheduler and timing mode."""

import unittest
from copy import deepcopy

from check_hf_long_first import CASES, spec
from test_hf_scan import eager, record


class TestRecords(unittest.TestCase):
    def test_schedule(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 79)
        self.assertEqual(len(s.normalize(rows)), 79)
        ids = [
            i
            for i, x in enumerate(rows)
            if x["benchmark"] == s.focus and x["workload"] in CASES
        ]
        self.assertEqual(len(ids), 6)
        for i in ids:
            x = rows[i]
            name = x["workload"]
            p = x["params"]
            self.assertEqual(p["cutoff"], 512 if name.endswith("_long") else 2048)
            for key in ("rows", "tokens", "rust", "input_sha256", "cutoff"):
                wrong = deepcopy(rows)
                wrong[i]["params"][key] = None
                with self.assertRaises(ValueError):
                    s.normalize(wrong)
            wrong = deepcopy(rows)
            wrong[i]["timing_mode"] = "eager"
            with self.assertRaises(ValueError):
                s.normalize(wrong)


if __name__ == "__main__":
    unittest.main()
