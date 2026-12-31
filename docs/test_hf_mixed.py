"""Reject a missing branch, wrong launch widths and unexpected timing fallback."""

import unittest
from copy import deepcopy

from check_hf_mixed import spec
from test_hf_scan import eager, record


class Measurements(unittest.TestCase):
    def test_mixed_workloads(self):
        suite = spec()
        self.assertEqual(len(suite.stable(eager(suite))), 107)
        rows = record(suite)
        self.assertEqual(len(suite.normalize(rows)), 107)
        selected = [
            (i, r) for i, r in enumerate(rows) if r["benchmark"] == "MixedExperts"
        ]
        self.assertEqual(len(selected), 12)
        self.assertEqual(
            {
                (r["params"]["requests"], r["params"]["part"], r["params"]["sharing"])
                for _, r in selected
            },
            {
                (n, p, s)
                for p in ("up", "down")
                for n, s in ((1, 1), (8, 1), (32, 1), (32, 4), (128, 8), (0, 0))
            },
        )
        i, row = next((i, r) for i, r in selected if r["workload"] == "up_shared")
        for field, value in (
            ("verified", False),
            ("params", {**row["params"], "w3": 129}),
            ("params", {**row["params"], "slots": 214}),
            ("kernel_sha", "0" * 40),
            ("timing_mode", "eager"),
            ("params", {**row["params"], "requests": 8}),
            ("params", {**row["params"], "sharing": 5}),
            ("params", {**row["params"], "part": "down"}),
        ):
            raw = deepcopy(rows)
            raw[i][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                suite.normalize(raw)
        with self.assertRaises(ValueError):
            suite.normalize(rows[:i] + rows[i + 1 :])


if __name__ == "__main__":
    unittest.main()
