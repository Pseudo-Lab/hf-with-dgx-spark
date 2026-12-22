"""Recalculate paired clocks and reject changed geometry or state fingerprints."""

import json
import unittest

import check_hf_ragged_delta as a


class TestPacked(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["attention"]}

    def test_rates(self):
        a.verify(self.data, False)
        summary = a.comparisons(self.data)
        self.assertEqual(summary.keys(), a.LENGTHS.keys())
        for group in a.LENGTHS:
            item = summary[group]
            self.assertEqual(len(item["us"]), 3)
            for i, j in ((0, 1), (1, 2), (0, 2)):
                stat = item["paired"][f"{i}_to_{j}"]
                self.assertEqual(len(stat["paired"]), 4)
                self.assertEqual(stat["wins"], sum(x > 1 for x in stat["paired"]))
                x, y = (
                    self.rows[a.PATHS[k] + "_" + group]["device_samples_ms"]
                    for k in (i, j)
                )
                self.assertAlmostEqual(
                    stat["paired"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
                )
                self.assertAlmostEqual(stat["speed"], item["us"][i] / item["us"][j])

    def test_data(self):
        row = self.rows["start_mixed8"]
        original = row["params"]
        self.assertEqual(original["chunks"], 12)
        for k, v in {
            "rows": 4,
            "tokens": 1,
            "chunks": 16,
            "output_words": original["output_words"] - 1,
            "input_sha256": "0" * 64,
            "reference_sha256": a.INPUTS["two8"]["reference_sha256"],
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
