"""Exercise the time rounding, concurrency and sampling checks."""

import unittest
from copy import deepcopy

import tandem_check as c


class Tandem(unittest.TestCase):
    def test_complete(self):
        d = c.ev.read(c.DEFAULT)
        self.assertEqual(d, c.result(d["traces"]))
        self.assertEqual(d["requests"], 120)
        eight = d["summary"]["greedy"]["groups"]["8"]
        self.assertEqual(eight["wall"], 166.85)
        self.assertEqual(eight["median_ttft"], 0.85245)
        self.assertEqual(eight["client_wall"], 21.295)

    def test_timestamp(self):
        for row in (
            [202, 0.1, 0, 0.1002, 5.0, 5.0],
            [202, 0.1, 0, 0.1, 0.1, 3.0],
            [201, 0.1, 0, 0.1, 4.1, 4.0],
            [201, 0.1, 0, 0.1, 4.1, float("inf")],
        ):
            with self.assertRaises(ValueError):
                c.check_row(row)
        c.check_row([202, 0.1, 0, 0.1001, 5.0, 5.0])

    def test_mutations(self):
        raw = c.ev.read(c.DEFAULT)["traces"]["sampled"]
        for key, value in (
            (("groups", "4", 1, "rates", 0), 191.22),
            (("groups", "1", 2, "rates", 1), 0.0),
            (("groups", "8", 1, "streams"), []),
            (("prompt", "2048", 1, 0), 4096),
            (("prompt", "8192", 1, 1), -0.25),
            (("single", "code"), []),
        ):
            changed = deepcopy(raw)
            parent = changed
            for item in key[:-1]:
                parent = parent[item]
            parent[key[-1]] = value
            with self.assertRaises(ValueError):
                c.summarize(changed)


if __name__ == "__main__":
    unittest.main()
