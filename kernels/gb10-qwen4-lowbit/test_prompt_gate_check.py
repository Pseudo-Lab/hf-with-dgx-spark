"""Detect incomplete gate comparisons, different coefficients and inflated counts."""

import copy
import unittest

import prompt_gate_check as c


class TableTest(unittest.TestCase):
    def test_proof(self):
        d = c.ev.read(c.OUT)
        self.assertEqual(
            c.verify(d),
            {
                "comparisons": 62914560,
                "full": 240 * 2**20,
                "compact": 39321600,
                "sigmoid": 131072,
            },
        )
        for field, value in (
            ("count", 32 * 65536 - 1),
            ("count", float(32 * 65536)),
            ("compact", 65536),
            ("scale", 1),
            ("source", "0" * 64),
        ):
            t = copy.deepcopy(d)
            t["layers"]["0"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.verify(t)
        d["layers"]["3"] = d["layers"].pop("2")
        with self.assertRaises(ValueError):
            c.verify(d)


if __name__ == "__main__":
    unittest.main()
