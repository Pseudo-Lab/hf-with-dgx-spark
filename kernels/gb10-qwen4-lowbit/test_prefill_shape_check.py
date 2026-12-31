"""Keep the projection boundary checks independent of PyTorch and CUDA."""

import unittest

import prefill_shape_check as cut


class TestShape(unittest.TestCase):
    def test_bins(self):
        self.assertEqual(
            cut.ranges([1, 0, 2, 2, 0, 0, 1]), [[13, 13], [15, 16], [19, 19]]
        )
        self.assertEqual(cut.ranges([]), [])

    def test_boundaries(self):
        sample = {
            "name": "z",
            "shape": [2048, 4096],
            "stress": False,
            "seed": 1263290 + 4096,
            "x": "1" * 64,
            "weight": "2" * 64,
            "whole": "3" * 64,
            "finite": True,
            "changed": [0] * 4 + [1] * 16 + [0] * (2048 - 32),
        }
        self.assertEqual(cut.matrix(sample, "z", False)["different_sizes"], 16)
        for index in (17, 32, 33, 2048):
            changed = sample["changed"][:]
            changed[index - 13] ^= 1
            with self.assertRaises(ValueError):
                cut.matrix({**sample, "changed": changed}, "z", False)

    def test_rounding(self):
        s = "9" * 64
        sample = {
            "name": "out",
            "shape": [4096, 2048],
            "stress": True,
            "seed": 1263291 + 2048,
            "x": s,
            "weight": s,
            "whole": s,
            "finite": True,
            "changed": [0] * 4 + [1] * 80 + [0] * (2048 - 96),
            "packs": [
                {
                    "one": s,
                    "packed": s,
                    "joint": ("8" * 64 if min(ns) <= 96 else s),
                    "lengths": ns,
                }
                for ns in cut.PACKS
            ],
            "cut": [
                {"span": span, "sha": s, "serial": s, "counts": [0] * (hi - lo + 1)}
                for span, (lo, hi) in cut.CUTS.items()
            ],
        }
        self.assertEqual(cut.matrix(sample, "out", True)["different_sizes"], 80)
        sample["packs"][-1]["joint"] = s
        with self.assertRaises(ValueError):
            cut.matrix(sample, "out", True)
        sample["packs"][-1]["joint"] = "8" * 64
        sample["cut"][1]["counts"][0] = 1
        with self.assertRaises(ValueError):
            cut.matrix(sample, "out", True)

    def test_matched_order(self):
        ns = [65] * 8
        sample = {
            "one": "8" * 64,
            "packed": "8" * 64,
            "joint": "7" * 64,
            "lengths": ns,
            "steps": cut.STEPS,
            "trials": [
                {"ns": 200000 if t == "one" else 100000, "op": t} for t in cut.ORDER
            ],
        }
        a = cut.times(sample, ns)
        self.assertEqual((a["ratio"], a["wins"], a["pairs"]), (2.0, 8, 8))
        sample["trials"][2]["op"] = "one"
        with self.assertRaises(ValueError):
            cut.times(sample, ns)


if __name__ == "__main__":
    unittest.main()
