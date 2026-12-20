"""Reject stale anchor scales and invalid low-order comparison evidence."""

import copy
import unittest

import silu_moments_check as m


class Checks(unittest.TestCase):
    def setUp(self):
        d = {
            "terms": [20.0, 19.0, 18.8],
            "coarse": [20.0, 19.0, 18.8],
            "column_changes": 0,
            "scale_changes": 0,
            "column": "a" * 64,
            "down": "b" * 64,
            "scale": "c" * 64,
            "abs_energy": 1.1,
        }
        self.old = {
            "layer": 3,
            "expert": 8,
            "sigma": [0.3, 0.5, 0.9],
            "cases": {k: copy.deepcopy(d) for k in m.CASES},
        }
        self.row = copy.deepcopy(self.old)
        m.audit(self.row, self.old)

    def test_tamper(self):
        for key, value in (
            ("down", "0" * 64),
            ("column_changes", 1),
            ("abs_energy", 0.25),
            ("terms", [20.0, 10.0, 19.0]),
            ("coarse", [1.0, 2.0, 3.0]),
        ):
            row = copy.deepcopy(self.row)
            row["cases"]["joint"][key] = value
            with self.assertRaises(ValueError):
                m.audit(row, self.old)

    def test_iterations(self):
        self.row["cases"]["silu3"]["coarse"][2] = 18.0
        with self.assertRaises(ValueError):
            m.audit(self.row, self.old)

    def test_aggregate(self):
        self.row["cases"]["silu"]["terms"][2] = 19.0
        z = m.compare([self.old, self.row], "silu", "base")
        self.assertEqual((z["wins"], z["same"]), (1, 1))
        self.assertAlmostEqual(z["gain"], 1 - 2.4 / 2.8)


if __name__ == "__main__":
    unittest.main()
