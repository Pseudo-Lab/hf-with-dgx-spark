"""Reject missing layer boundaries, bit flips and unbalanced timing."""

import unittest

import row_norm_check as c


class Residual(unittest.TestCase):
    def test_layout(self):
        grid = {
            "ple": [
                ["ple_independent_ids", 32, 1, 16, 6],
                ["ple_independent_filter", 1024, 1, 256, 7],
            ],
            "residual": [],
        }
        c.layout(grid, False)
        grid["residual"] = [["residual_decode", 128, 1, 128, 6]] * 79
        c.layout(grid, True)
        with self.assertRaises(ValueError):
            c.layout(grid, False)
        grid["residual"].append(grid["residual"][0])
        with self.assertRaises(ValueError):
            c.layout(grid, True)

    def test_micro(self):
        d = {
            "shape": [128, 1, 8192],
            "calls": 48,
            "proof": [[["4" * 64, "4" * 64] for _ in range(2)] for _ in range(16)],
            "trials": [
                [
                    [k, 48000 if k == "fused" else 96000]
                    for k in c.ORDER[:: 1 if i % 2 == 0 else -1]
                ]
                for i in range(16)
            ],
        }
        self.assertEqual(c.micro(d, 128)["us"], [2, 1])
        self.assertEqual(c.micro(d, 128)["wins"], 8)
        with self.assertRaises(ValueError):
            c.micro(d, 32)
        d["proof"][-1][-1][0] = "2" * 64
        with self.assertRaises(ValueError):
            c.micro(d, 128)
        d["proof"][-1][-1][0] = "4" * 64
        d["trials"][1].reverse()
        with self.assertRaises(ValueError):
            c.micro(d, 128)


if __name__ == "__main__":
    unittest.main()
