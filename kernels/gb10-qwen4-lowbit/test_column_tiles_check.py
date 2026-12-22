"""Catch broken shape and route accounting without the model or the GPU."""

import unittest

import column_tiles_check as c
import tile_roll_check as tile


class Columns(unittest.TestCase):
    def test_two_blocks_per_down_cta(self):
        p = dict.fromkeys(("up", "down"), "col4")
        self.assertEqual(
            tile.launches(p),
            [
                ["w3_column_tiles_up", 16, 256, 128],
                ["w3_column_tiles_down", 16, 256, 128],
            ]
            * 40,
        )
        self.assertEqual(c.BYTES, 50 * 2**20)

    def test_population(self):
        trace = {
            "live": 40 * 511,
            "sha256": c.LABELS,
            "histograms": [[40 * 248] + [0] * 31 + [40 * 8] for _ in range(511)],
        }
        entry = c.distribution(trace)["248"]
        self.assertEqual(entry["mean_jobs"], 320)
        self.assertEqual(entry["four_fragments"], 8 * 320)
        self.assertEqual(entry["unique_weight_bytes"], 8 * 320 * 1228800)
        trace["histograms"][-1][-2:] = [1, 319]
        with self.assertRaises(ValueError):
            c.distribution(trace)
        trace["histograms"].pop()
        with self.assertRaises(ValueError):
            c.distribution(trace)

    def test_projection(self):
        h = "e" * 64
        seq = [["vector", 4000], ["column", 2000]]
        d = {
            key: {
                "outputs": dict.fromkeys(c.ORDER, h),
                "expected": h,
                "trials": [seq, seq[::-1]] * 8,
            }
            for key in c.SIDES
        }
        self.assertEqual(c.projection(d)["down"]["wins"], 8)
        d["up"]["outputs"]["vector"] = "d" * 64
        with self.assertRaises(ValueError):
            c.projection(d)
        d["up"]["outputs"]["vector"] = h
        d["down"]["trials"].reverse()
        with self.assertRaises(ValueError):
            c.projection(d)


if __name__ == "__main__":
    unittest.main()
