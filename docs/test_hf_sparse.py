"""Reject a changed mask, reference, signed-zero count, kernel or timing path."""

import unittest
from copy import deepcopy

from check_hf_sparse import spec
from test_hf_scan import eager, record


class SparseTest(unittest.TestCase):
    def test_workloads(self):
        suite = spec()
        self.assertEqual(len(suite.normalize(record(suite))), 31)
        self.assertEqual(len(suite.stable(eager(suite))), 31)
        self.assertEqual(len(suite.params), 9)
        self.assertEqual(suite.header()["input_and_output_bits"], suite.params)

    def test_controls(self):
        suite = spec()
        for field, wrong in (
            ("tokens", 2175),
            ("symbol", "attend"),
            ("last_tile_negative_zeros", 0),
            ("inputs_sha256", "0" * 64),
            ("reference_sha256", "0" * 64),
        ):
            rows = deepcopy(record(suite))
            ref = next(v for v in rows if v["workload"] == "tiny_sparse")
            ref["params"][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                suite.normalize(rows)

    def test_paths(self):
        suite = spec()
        rows = record(suite)
        next(v for v in rows if v["workload"] == "blocks_plain")["timing_mode"] = (
            "eager"
        )
        with self.assertRaisesRegex(ValueError, "fallback"):
            suite.normalize(rows)


if __name__ == "__main__":
    unittest.main()
