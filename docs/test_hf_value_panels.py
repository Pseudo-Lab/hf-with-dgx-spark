"""Reject changes in QSA dispatch, input bits, signed zeros and timings."""

import json
import unittest

import check_hf_value_panels as a


class TestPanels(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["attention"]}

    def test_rates(self):
        a.verify(self.data, False)
        summary = a.comparisons(self.data)
        self.assertEqual(summary.keys(), a.SIZES.keys())
        self.assertEqual(len(self.rows), 20)
        for group in a.SIZES:
            s = summary[group]
            self.assertEqual(len(s["paired_ratios"]), 4)
            self.assertEqual(s["wins"], sum(x > 1 for x in s["paired_ratios"]))
            x, y = (
                self.rows[group + "_" + k]["device_samples_ms"]
                for k in a.policies(group)
            )
            self.assertAlmostEqual(
                s["paired_ratios"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
            )
            self.assertAlmostEqual(s["speedup"], s["auto_ms"] / s["values8_ms"])

    def test_clock(self):
        row = self.rows["tiny_bands8"]
        for key, bad in (
            ("iterations", 25),
            ("ref_wall_mean_ms", 1.0),
            ("device_speedup", 2.0),
            ("verified", 1),
            ("device_samples_ms", [0] * 5),
        ):
            with self.subTest(field=key):
                original = row[key]
                row[key] = bad
                with self.assertRaises(ValueError):
                    a.verify(self.data, False)
                row[key] = original

    def test_data(self):
        row = self.rows["tiny_bands8"]
        original = row["params"]
        self.assertEqual(original["last_tile_negative_zeros"], 132546)
        for k, v in {
            "symbol": "attend_bands",
            "tokens": 1,
            "last_tile_negative_zeros": 0,
            "inputs_sha256": "0" * 64,
            "reference_sha256": a.INPUTS["p30720"]["reference_sha256"],
        }.items():
            row["params"] = original | {k: v}
            with self.subTest(field=k), self.assertRaises(ValueError):
                a.verify(self.data, False)
        row["params"] = original
        row["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            a.verify(self.data, False)


if __name__ == "__main__":
    unittest.main()
