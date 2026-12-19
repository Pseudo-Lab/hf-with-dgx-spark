"""Reject missing trials, wrong output bits, order drift and bad event times."""

from copy import deepcopy
import unittest

import indexed_head_check as c


class Indexed(unittest.TestCase):
    def setUp(self):
        hashes = dict.fromkeys(c.MODES, "d" * 64)
        times = dict(zip(c.MODES, (12, 16, 9), strict=True))
        self.d = {
            "input": "a" * 64,
            "reference": "d" * 64,
            "eager": hashes,
            "graph": dict(hashes),
            "runs": [[[k, times[k]] for k in row] for row in c.order()],
        }

    def test_time(self):
        t = c.aggregate(self.d)
        self.assertEqual(t["wins"]["pointer"], 24)
        self.assertEqual(t["speedup"]["split"], 12 / 9)

    def test_order(self):
        self.d["runs"][1].reverse()
        with self.assertRaises(ValueError):
            c.aggregate(self.d)

    def test_bits(self):
        for kind in ("eager", "graph"):
            sample = deepcopy(self.d)
            sample[kind]["index"] = "0" * 64
            with self.assertRaises(ValueError):
                c.aggregate(sample)

    def test_time_guard(self):
        for t in (False, 0, -1, float("nan"), float("inf")):
            self.d["runs"][-1][2][1] = t
            with self.assertRaises(ValueError):
                c.aggregate(self.d)


if __name__ == "__main__":
    unittest.main()
