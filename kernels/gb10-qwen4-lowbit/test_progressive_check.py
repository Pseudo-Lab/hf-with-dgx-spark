"""Reject mismatched expert outputs and non-paired timing evidence."""

import unittest

import progressive_check as check


class Compare(unittest.TestCase):
    def setUp(self):
        self.row = {
            "order": check.ORDER,
            "replays": check.REPLAY,
            "ns": [2000 if c == "A" else 1000 for c in check.ORDER],
            "calls": 4,
            "m": 1024,
            "elements": 1024 * check.N,
            "equal": "a" * 64,
            "reference": "a" * 64,
            "carrier": "a" * 64,
            "ids": "b" * 64,
            "x": "c" * 64,
            "bytes": 32,
            "carrier_bytes": 64,
        }

    def test_paired(self):
        result = check.times(self.row, 2, 4)
        self.assertEqual(result["speedup"], 2)
        self.assertEqual(result["faster"], 8)

    def test_changed(self):
        for key, x in (
            ("order", "AB" * 8),
            ("ns", [1] * 15),
            ("calls", 3),
            ("bytes", 25),
            ("m", 1),
            ("reference", "d" * 64),
            ("equal", "d" * 64),
            ("replays", False),
            ("carrier", "a" * 63),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.times({**self.row, key: x}, 2, 4)


if __name__ == "__main__":
    unittest.main()
