"""Check the screen/test boundary and exact signed table format."""

import copy
import unittest

import lane_fit_check as check


class Fits(unittest.TestCase):
    def test_table(self):
        for bad in (-1, 65536, 0.0, True):
            with self.assertRaises(ValueError):
                check.as_float(bad)
        self.assertEqual(check.as_float(0xBF80), -1.0)
        with self.assertRaises(ValueError):
            check.grid("3", [[0] * 8] * 16)
        base = [0xBF80, 0xBF00, 0x3F00, 0x3F80]
        with self.assertRaisesRegex(ValueError, "sign reflection"):
            check.grid("2", [base] * 16)
        with self.assertRaisesRegex(ValueError, "Different signed grid"):
            check.grid("2", [base, [x ^ 32768 for x in base]] * 8)

    def test_screening(self):
        data = {}
        for key in check.MODES:
            chosen = key in ("lane-2-2", "lane-3-2")
            steps = check.STEPS + check.EXTRA if chosen else check.STEPS
            data[key] = [
                [
                    i,
                    0.05,
                    (0.04 if chosen else 0.03)
                    if i > 96
                    else (0.05 if chosen else 0.06),
                ]
                for i in steps
            ]
        scores = check.fits(data)
        self.assertEqual(scores["lane-2-2"], 0.05)
        for field, value in ((0, 99), (1, -1), (2, 0.09), (2, float("nan"))):
            bad = copy.deepcopy(data)
            bad["lane-3-2"][6][field] = value
            with self.assertRaises(ValueError):
                check.fits(bad)
        del data["row-2-4"]
        with self.assertRaises(ValueError):
            check.fits(data)

    def test_disjoint(self):
        for i in range(40):
            for op in (0, 1):
                ids = [
                    4 * slot + (3 * i + op + panel) % 4
                    for slot in range(64)
                    for panel in range(4)
                ]
                self.assertEqual(sorted(ids), list(range(256)))


if __name__ == "__main__":
    unittest.main()
