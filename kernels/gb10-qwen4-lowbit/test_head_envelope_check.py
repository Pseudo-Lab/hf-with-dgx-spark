"""Tamper tests for the all-row score interval audit."""

import unittest

import head_envelope_check as c


def row(n):
    return {
        "positions": n,
        "scores": n * c.ev.V,
        "kept": n * c.ev.V,
        "changed": 0,
        "unmasked": 0,
        "without_eos": 0,
        "bad_upper": 0,
        "bad_lower": 0,
        "tie": n,
        "forced": int(n == 8),
    }


class Envelopes(unittest.TestCase):
    def test_outliers(self):
        rows = [row(n) for n in range(1, 9)]
        v = c.summarize(rows, list(range(1, 9)))
        self.assertEqual(v["scores"], 36 * c.ev.V)
        for field, value in (
            ("forced", 0),
            ("kept", c.ev.V),
            ("tie", 0),
            ("positions", 2),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.summarize(rows[:-1] + [{**rows[-1], field: value}], list(range(1, 9)))

    def test_alignment(self):
        r = row(2)

        def go(**changes):
            return c.summarize([{**r, **changes}], [2], [[2, c.ev.V * 2]])

        self.assertEqual(go()["positions"], 2)
        for k, v in (
            ("kept", 100),
            ("changed", -1),
            ("unmasked", 3),
            ("bad_lower", 1),
            ("bad_upper", 1),
            ("positions", True),
            ("tie", 3),
            ("forced", 1),
            ("scores", 0),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                go(**{k: v})

    def test_empty(self):
        with self.assertRaises(ValueError):
            c.summarize([], [], [])


if __name__ == "__main__":
    unittest.main()
