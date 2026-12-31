"""Require the three W3 cases to use the same inputs and shape."""

import unittest
from copy import deepcopy

from check_hf_w3_loads import CASES, spec
from test_hf_scan import eager, record


class Capture(unittest.TestCase):
    def test_update(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 175)
        self.assertEqual(len(s.normalize(rows)), 175)
        ids = [
            i
            for i, r in enumerate(rows)
            if r["benchmark"] == s.focus and r["workload"] in CASES
        ]
        self.assertEqual(len(ids), 18)
        for i in ids:
            p = rows[i]["params"]
            self.assertEqual(p["layer"], 17)
            for k in ("layer", "step", "layout", "projection", "experts", "inputs"):
                wrong = deepcopy(rows)
                wrong[i]["params"][k] = False if k == "step" else None
                with self.assertRaises(ValueError):
                    s.normalize(wrong)
        with self.assertRaises(ValueError):
            s.normalize(rows[: ids[0]] + rows[ids[0] + 1 :])
        bad = deepcopy(rows)
        bad[ids[0]]["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            s.normalize(bad)


if __name__ == "__main__":
    unittest.main()
