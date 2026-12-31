"""Exercise paired gate timings and reject inconsistent graph reports."""

import json
import unittest

import check_hf_delta_gate as a


class Gates(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        a.verify(self.data, False)
        results = a.comparisons(self.data)
        self.assertEqual(results.keys(), a.SHAPES.keys())
        for key, v in results.items():
            self.assertEqual(v["us"].keys(), set(a.PATHS))
            self.assertEqual(min(v["us"].values()), v["us"][v["fastest"]])
            self.assertEqual(v["paired"].keys(), set(a.PATHS) - {"native"})
            for m, pair in v["paired"].items():
                self.assertEqual(len(pair["paired"]), 4)
                self.assertEqual(sum(x > 1 for x in pair["paired"]), pair["wins"])
                self.assertAlmostEqual(pair["speed"], v["us"]["native"] / v["us"][m])
                x, y = (
                    self.rows[key + "_" + k]["device_samples_ms"] for k in ("native", m)
                )
                self.assertAlmostEqual(
                    pair["paired"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
                )

    def test_identity(self):
        row = self.rows["mixed8_decay"]
        original = row["params"]
        for k, v in {
            "tokens": 4,
            "lengths": original["lengths"][::-1],
            "output_bytes": 8192,
            "work_items": 1,
            "lookup_bytes": 8519680,
            "mode": "rates",
            "input_sha256": "0" * 64,
            "reference_sha256": "f" * 64,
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
