"""Exercise streak boundaries, order and partial expert overlap."""

import unittest

import route_streaks as r


class TestStreaks(unittest.TestCase):
    def test_streaks(self):
        first = bytes(range(8))
        second = bytes(range(1, 9))
        row = r.streaks([first, first[::-1], first, second, second])
        self.assertEqual(row["set"], {3: 1, 2: 1})
        self.assertEqual(row["ordered"], {1: 3, 2: 1})
        self.assertEqual(row["overlap"], {7: 1, 8: 3})
        self.assertEqual(r.combine([row, row])["set"], {3: 2, 2: 2})
        with self.assertRaises(ValueError):
            r.streaks([bytes(8)])
        with self.assertRaises(ValueError):
            r.streaks([first[:7]])

    def test_eligibility(self):
        first = bytes(range(8))
        second = bytes(range(8, 16))
        streams = r.combine(
            [
                r.streaks([first] * 32 + [second] * (r.rt.STEPS - 32)),
                r.streaks([second] * r.rt.STEPS),
            ]
        )
        out = r.summary(streams, 2)
        self.assertEqual(out["ordered"]["longest"], r.rt.STEPS)
        self.assertEqual(out["overlap"][0], 1)
        self.assertEqual(
            out["set"]["thresholds"]["32"],
            {
                "runs": 3,
                "positions": 2 * r.rt.STEPS,
                "after_history": 2 * r.rt.STEPS - 96,
                "at_threshold": 2 * r.rt.STEPS - 93,
            },
        )
        with self.assertRaises(ValueError):
            r.summary(streams, 1)


if __name__ == "__main__":
    unittest.main()
