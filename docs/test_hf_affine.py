"""An incomplete sweep must not qualify as the checked W4 head."""

import unittest
from copy import deepcopy

from check_hf_affine import spec
from test_hf_scan import eager, record


class Vocab(unittest.TestCase):
    def test_workloads(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 133)
        self.assertEqual(len(s.normalize(rows)), 133)
        cases = [
            (i, row)
            for i, row in enumerate(rows)
            if row["benchmark"] == "AffineMaximum"
        ]
        self.assertEqual(len(cases), 6)
        self.assertEqual(
            {(r["params"]["positions"], r["params"]["native"]) for i, r in cases},
            {(n, v) for n in (2, 4, 8) for v in (False, True)},
        )
        for i, r in cases:
            p = r["params"]
            self.assertEqual(p["vocab"], 248320)
            self.assertEqual(p["group"], 32)
            for k, val in (
                ("verified", False),
                ("timing_mode", "eager"),
                ("params", {**p, "native": int(p["native"])}),
                ("params", {**p, "group": 64}),
                ("benchmark_sha", "f" * 64),
                ("params", {**p, "positions": 7}),
            ):
                bad = deepcopy(rows)
                bad[i][k] = val
                with (
                    self.subTest(label=r["workload"], key=k),
                    self.assertRaises(ValueError),
                ):
                    s.normalize(bad)
            with self.assertRaises(ValueError):
                s.normalize(rows[:i] + rows[i + 1 :])


if __name__ == "__main__":
    unittest.main()
