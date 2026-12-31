"""Reject a missing branch, wrong launch widths and unexpected timing fallback."""

import unittest
from copy import deepcopy

from check_hf_w3_routes import spec
from test_hf_scan import eager, record


class Measurements(unittest.TestCase):
    def test_routes(self):
        suite = spec()
        self.assertEqual(len(suite.stable(eager(suite))), 95)
        rows = record(suite)
        self.assertEqual(len(suite.normalize(rows)), 95)
        selected = [(i, r) for i, r in enumerate(rows) if r["benchmark"] == "W3Routes"]
        self.assertEqual(len(selected), 12)
        self.assertEqual(
            {
                (r["params"]["requests"], r["params"]["part"], r["params"]["sharing"])
                for _, r in selected
            },
            {(8, "up", 1), (8, "up", 8)}
            | {(32, p, s) for p in ("up", "down") for s in (1, 3, 4, 5, 32)},
        )
        i, row = next((i, r) for i, r in selected if r["workload"] == "up_4")
        for field, value in (
            ("verified", False),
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
