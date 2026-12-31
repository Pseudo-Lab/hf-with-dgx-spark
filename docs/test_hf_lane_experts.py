"""Require the pairs of signed expert stores to use the same inputs and shape."""

import unittest
from copy import deepcopy

from check_hf_lane_experts import CASES, spec
from test_hf_scan import eager, record


class Capture(unittest.TestCase):
    def test_update(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 189)
        self.assertEqual(len(s.normalize(rows)), 189)
        ids = [
            i
            for i, r in enumerate(rows)
            if r["benchmark"] == s.focus and r["workload"] in CASES
        ]
        self.assertEqual(len(ids), 8)
        for i in ids:
            p = rows[i]["params"]
            self.assertEqual(p["positions"], 4)
            for k in (
                "positions",
                "experts",
                "up",
                "bits",
                "padded",
                "bytes",
                "input_sha256",
            ):
                wrong = deepcopy(rows)
                wrong[i]["params"][k] = int(p[k]) if k in ("up", "padded") else None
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
