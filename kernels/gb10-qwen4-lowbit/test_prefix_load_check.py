"""Avoid confusing peak allocated bytes with stored weights or elapsed time."""

import unittest

import prefix_load_check as check


class Loads(unittest.TestCase):
    def test_ledger(self):
        d = {
            "order": check.ORDER,
            "bytes": 1024,
            "book": 64,
            "low": "a" * 64,
            "expected": "a" * 64,
            "output": "c" * 64,
            "control": "c" * 64,
            "runs": [
                [4000, 8192] if tag == "A" else [1000, 2048] for tag in check.ORDER
            ],
        }
        s = check.stats(d, 4096, 2)
        self.assertEqual(s["speedup"], 4)
        self.assertEqual(s["reduction"], 0.75)
        for key, val in (
            ("order", "AB" * 4),
            ("bytes", 512),
            ("book", 0),
            ("low", "0" * 64),
            ("control", "1" * 64),
            ("runs", d["runs"][:-1]),
            ("runs", [[1, 512]] * 8),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.stats({**d, key: val}, 4096, 2)


if __name__ == "__main__":
    unittest.main()
