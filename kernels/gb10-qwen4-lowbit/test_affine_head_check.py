"""Run with the standard library. Verify that no retained position goes missing."""

import copy
import unittest

import affine_head_check as a


class Tests(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(a.widths([[2, 1], [1, 1]], "A", 6), [3, 2, 1])
        self.assertEqual(a.widths([[2, 1], [1, 1]], "C", 5), [3, 2])
        with self.assertRaises(ValueError):
            a.widths([[2, 1], [1, 1]], "C", 7)

    def test_size(self):
        self.assertEqual(a.BYTES, 271173632)
        self.assertEqual(a.NATIVE_BYTES, 1986560)
        self.assertLess(27743878904 + a.NATIVE_BYTES, a.budgets.PARAMETERS // 2)
        self.assertTrue(a.settings("S", native=True)["native_head"])
        self.assertNotIn("native_head", a.settings("F", native=True))
        self.assertEqual(a.settings("S")["screen_bits"], 4)
        self.assertFalse(a.settings("F")["screen_head"])
        self.assertGreater(27743878904 + a.BYTES, a.budgets.PARAMETERS // 2)

    def test_micro(self):
        sample = {
            "rows": [[2, 3], [8, 128]],
            "ns": [300 if k == "F" else 100 for k in a.MICRO],
            "sha": "a" * 64,
        }
        target = a.micro(sample, [2, 8])
        self.assertEqual(target["kept"], 131)
        self.assertAlmostEqual(target["speedup"], 3)
        for val in (True, 1, -1, 2 * a.ev.V + 1):
            changed = copy.deepcopy(sample)
            changed["rows"][0][1] = val
            with self.assertRaises(ValueError):
                a.micro(changed, [2, 8])
        with self.assertRaises(ValueError):
            a.micro(sample, [8, 2])

    def test_halves(self):
        rows = [
            {
                "key": key,
                "timed": {
                    name: {"total_ns": 80 if key[-1] == "S" else 100}
                    for name in a.duo.CASES
                },
            }
            for key in a.ORDER
        ]
        result = a.compare(rows)
        self.assertEqual(result["A"]["both"]["pct"], 25)
        self.assertEqual(result["C"]["diary"]["halves"], [25, 25])


if __name__ == "__main__":
    unittest.main()
