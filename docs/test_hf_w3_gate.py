"""Exercise paired gate timings and reject inconsistent graph reports."""

import json
import unittest

import check_hf_w3_gate as a


class Gates(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        a.verify(self.data, False)
        results = a.comparisons(self.data)
        self.assertEqual(results.keys(), a.SHAPES.keys())
        for key, v in results.items():
            self.assertEqual(v["us"].keys(), a.PATHS.keys())
            self.assertEqual(min(v["us"].values()), v["us"][v["fastest"]])
            self.assertEqual(v["paired"].keys(), set(a.PATHS) - {"split"})
            for m, pair in v["paired"].items():
                self.assertEqual(len(pair["paired"]), 4)
                self.assertEqual(sum(x > 1 for x in pair["paired"]), pair["wins"])
                self.assertAlmostEqual(pair["speed"], v["us"]["split"] / v["us"][m])
                x, y = (
                    self.rows[key + "_" + k]["device_samples_ms"] for k in ("split", m)
                )
                self.assertAlmostEqual(
                    pair["paired"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
                )

    def test_identity(self):
        row = self.rows["spread_n8_shared2"]
        original = row["params"]
        for k, v in {
            "tokens": 4,
            "experts": 8,
            "output_elements": 8192,
            "warps": 4,
            "layout": "vectors",
            "mode": "twin",
            "pattern": "common",
            "input_sha256": "0" * 64,
            "reference_sha256": a.INPUTS["common_n8"]["reference_sha256"],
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
