"""Require the same positions and both histories for all 32 slots."""

import unittest

import group_ple_check as c


class History(unittest.TestCase):
    def test_call(self):
        c.layout([], False)
        with self.assertRaises(ValueError):
            c.layout([], True)
        with self.assertRaises(ValueError):
            c.layout(
                [
                    ["ple_independent_ids", 32, 1, 32, 6],
                    ["ple_independent_filter", 1024, 1, 256, 7],
                ],
                True,
            )

    def test_positions(self):
        x = {"shape": [64, 2, 32, 1, 64], "per_slot": "1" * 64, "grouped": "1" * 64}
        self.assertEqual(c.rotary(x), 262144)
        x["shape"][-1] = 128
        with self.assertRaises(ValueError):
            c.rotary(x)

    def test_timeline(self):
        def proof(n):
            return [["3" * 64, "3" * 64] for _ in range(n)]

        d = {
            "before": proof(2),
            "proof": [proof(18) for _ in range(16)],
            "trials": [
                [
                    [k, 4 if k == "slots" else 3]
                    for k in c.ORDER[:: 1 if i % 2 == 0 else -1]
                ]
                for i in range(16)
            ],
        }
        self.assertEqual(c.micro(d)["wins"], 8)
        d["proof"][-1][-1][1] = "2" * 64
        with self.assertRaises(ValueError):
            c.micro(d)
        d["proof"][-1] = proof(18)
        d["trials"][4].reverse()
        with self.assertRaises(ValueError):
            c.micro(d)


if __name__ == "__main__":
    unittest.main()
