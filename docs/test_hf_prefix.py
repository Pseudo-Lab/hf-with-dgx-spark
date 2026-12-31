"""An incomplete sweep must not qualify for the three expert widths."""

import unittest
from copy import deepcopy

from check_hf_prefix import spec
from test_hf_scan import eager, record


class Prefix(unittest.TestCase):
    def test_workloads(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 139)
        self.assertEqual(len(s.normalize(rows)), 139)
        cases = [
            (i, row)
            for i, row in enumerate(rows)
            if row["benchmark"] == "NestedExperts"
        ]
        self.assertEqual(len(cases), 6)
        self.assertEqual(
            {(r["params"]["bits"], r["params"]["up"]) for i, r in cases},
            {(n, v) for n in (2, 3, 4) for v in (False, True)},
        )
        for i, r in cases:
            p = r["params"]
            self.assertEqual(p["experts"], 32)
            self.assertEqual(p["positions"], 4)
            for k, val in (
                ("verified", False),
                ("timing_mode", "eager"),
                ("params", {**p, "up": int(p["up"])}),
                ("params", {**p, "positions": 64}),
                ("benchmark_sha", "f" * 64),
                ("params", {**p, "bits": 7}),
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
