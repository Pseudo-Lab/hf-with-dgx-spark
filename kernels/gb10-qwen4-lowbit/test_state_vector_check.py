"""Reject switches of state layout, release schedule and order."""

import unittest

import state_vector_check as c


class StateVector(unittest.TestCase):
    def test_switch(self):
        z = [0, 1, 2, 3, 4, 5, 6, 15]
        for tag in c.ORDER:
            vector = tag == "vector"
            tail = [i + 16 * vector for i in z]
            good = {
                "commands": z + tail * 62 + tail[:7],
                "release": [[7, vector]],
                "restores": 120 * vector,
            }
            c.modes(tag, good)
            for fault in [
                {"commands": good["commands"][:-1]},
                {"release": []},
                {"restores": 1},
                {"commands": tail * 64},
            ]:
                with self.assertRaises(ValueError):
                    c.modes(tag, good | fault)
            with self.assertRaises(ValueError):
                c.modes(c.ORDER[int(not vector)], good)

    def test_combined(self):
        order = ("scalar", "tiles", "both", "vector")
        self.assertEqual(c.COMBINED, order)
        runs = [
            {"layout": k, "ns": n, "events": [{"first_ns": 1}]}
            for k, n in zip(
                order + order[::-1], (10, 5, 3, 9, 18, 6, 10, 20), strict=True
            )
        ]
        r = c.summary(runs, combined=True)
        self.assertEqual(r["scalar/tiles"]["pairs"], [2, 2])
        self.assertAlmostEqual(r["vector/both"]["speedup"], 3)
        self.assertEqual(r["scalar/vector"]["pairs"], [10 / 9, 10 / 9])
        self.assertEqual(c.switches("both"), (True, True))
        with self.assertRaises(ValueError):
            c.summary(runs[1:], combined=True)
        with self.assertRaises(ValueError):
            c.summary(runs)
        with self.assertRaises(ValueError):
            c.switches("unknown")
        good = [["gather_tile_vectors_live", 256, 1, 32, 5]] * 40
        c.validate_gather(good, True)
        with self.assertRaises(ValueError):
            c.validate_gather(good, False)
        with self.assertRaises(ValueError):
            c.validate_gather(good[1:], True)
        with self.assertRaises(ValueError):
            c.validate_gather([["gather_tile_vectors_live", 256, 1, 32, 3]] * 40, True)

    def test_schedule(self):
        runs = [
            {"layout": k, "ns": v, "events": [{"first_ns": 1000000}]}
            for k, v in zip(c.TRIALS, (4, 2, 4, 8), strict=True)
        ]
        row = c.summary(runs)
        self.assertEqual(row["speedup"], 2)
        self.assertEqual(row["pairs"], [2, 2])
        self.assertEqual(row["tokens"], 32 * 512)
        self.assertEqual(row["scalar"]["first_ms"], 1)
        runs.reverse()
        runs[0], runs[1] = runs[1], runs[0]
        with self.assertRaises(ValueError):
            c.summary(runs)


if __name__ == "__main__":
    unittest.main()
