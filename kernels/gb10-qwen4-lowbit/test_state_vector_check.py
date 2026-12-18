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
