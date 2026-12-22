"""Reject changes to precision, projection dimensions or captured timings."""

import unittest
from copy import deepcopy

from check_hf_dflux import spec
from test_hf_scan import eager, record


class DFluxOutput(unittest.TestCase):
    def setUp(self):
        self.suite = spec()
        self.rows = record(self.suite)

    def test_all(self):
        self.assertEqual(len(self.suite.stable(eager(self.suite))), 24)
        table = self.suite.normalize(self.rows)
        self.assertEqual(len(table), 24)
        self.assertEqual(
            sorted(k for k in table if k.startswith("DFluxOutput.")),
            ["DFluxOutput.w4", "DFluxOutput.w8"],
        )
        for rows in (self.rows[:-1], self.rows + self.rows[-1:]):
            with self.assertRaises(ValueError):
                self.suite.normalize(rows)

    def test_shape(self):
        for k, v in (
            ("bits", 4),
            ("positions", 7),
            ("k", 6144),
            ("n", 4096),
            ("bits", 8.0),
        ):
            rows = deepcopy(self.rows)
            w8 = next(
                row
                for row in rows
                if row["benchmark"] == "DFluxOutput" and row["workload"] == "w8"
            )
            w8["params"][k] = v
            with self.assertRaises(ValueError):
                self.suite.normalize(rows)

    def test_capture(self):
        for k, v in (
            ("timing_mode", "eager"),
            ("verified", False),
            ("device_speedup", 1.0),
            ("device_samples_ms", [1.0] * 24),
        ):
            rows = deepcopy(self.rows)
            next(row for row in rows if row["benchmark"] == "DFluxOutput")[k] = v
            with self.assertRaises(ValueError):
                self.suite.normalize(rows)


if __name__ == "__main__":
    unittest.main()
