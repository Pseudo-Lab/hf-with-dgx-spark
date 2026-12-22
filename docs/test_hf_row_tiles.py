"""Recalculate paired clocks and reject changed geometry or output fingerprints."""

import json
import unittest

import check_hf_row_tiles as a


class TestLongJobs(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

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
                    self.rows[f"{group}_r{a.PATHS[k]}"]["device_samples_ms"]
                    for k in (i, j)
                )
                self.assertAlmostEqual(
                    stat["paired"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
                )
                self.assertAlmostEqual(stat["speed"], item["us"][i] / item["us"][j])

    def test_power(self):
        result = a.comparisons(self.data)
        self.assertEqual(
            sum(
                len(row) for item in result.values() for row in item["limited"].values()
            ),
            3,
        )
        self.assertEqual(
            result["bf16_p32257"]["limited"][64], ["focus-a", "bits-a", "focus-b"]
        )
        record = self.rows["bf16_p32257_r128"]
        self.assertAlmostEqual(
            result["bf16_p32257"]["control"][1],
            sum(record["ref_device_samples_ms"]) / sum(record["device_samples_ms"]),
        )
        sample = self.data["power"]["bits-a"]["bf16_p32257_r64"]
        sample["limited"] = False
        with self.assertRaises(ValueError):
            a.verify(self.data, False)

    def test_data(self):
        row = self.rows["w3_p32257_r96"]
        original = row["params"]
        self.assertEqual(sum(a.counts(False)[32257]), 8 * 32257)
        for k, v in {
            "rows": 4,
            "tokens": 1,
            "width": 64,
            "jobs": original["jobs"][::-1] + [1],
            "layer": 18,
            "weights": "bf16",
            "output_elements": original["output_elements"] - 1,
            "input_sha256": "0" * 64,
            "reference_sha256": a.INPUTS["bf16_p32257"]["reference_sha256"],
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
