"""Check metadata and workload matching for the additional CLI cases."""

import unittest
from copy import deepcopy

from check_hf_residual import spec
from test_hf_scan import eager, record


class Tests(unittest.TestCase):
    def test_current_set(self):
        suite = spec()
        rows = record(suite)
        self.assertEqual(len(suite.normalize(rows)), 83)
        self.assertEqual(len(suite.stable(eager(suite))), 83)
        idx = next(
            i
            for i, row in enumerate(rows)
            if row["benchmark"] == "InjectAndNormalize" and row["workload"] == "partial"
        )
        for field, update in (
            ("params", None),
            ("params", {"tokens": 1024, "groups": 4, "width": 2048}),
            ("params", {"tokens": 1025, "groups": 4.0, "width": 2048}),
            ("timing_mode", "eager"),
            ("kernel_sha", "0" * 40),
            ("verified", False),
        ):
            altered = deepcopy(rows)
            altered[idx][field] = update
            with (
                self.subTest(field=field, update=update),
                self.assertRaises(ValueError),
            ):
                suite.normalize(altered)
        for cases in (rows[:80], rows + rows[:1]):
            with self.assertRaises(ValueError):
                suite.normalize(cases)


if __name__ == "__main__":
    unittest.main()
