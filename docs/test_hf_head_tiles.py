"""Check the panel layout, reference fingerprints and paired GPU clocks."""

import json
import unittest

import check_hf_head_tiles as a


class TestHeads(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(a.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        a.verify(self.data, False)
        summary = a.comparisons(self.data)
        self.assertEqual(summary.keys(), a.SHAPES.keys())
        self.assertEqual(len(self.rows), 24)
        for group in a.SHAPES:
            item = summary[group]
            self.assertEqual(set(item["us"]), set(a.PATHS))
            for k in list(a.PATHS)[1:]:
                r = item["paired"][k]
                self.assertEqual(len(r["paired"]), 4)
                self.assertEqual(r["wins"], sum(x > 1 for x in r["paired"]))
                x, y = (
                    self.rows[group + "_" + m]["device_samples_ms"]
                    for m in ("rows32", k)
                )
                self.assertAlmostEqual(
                    r["paired"][a.cli.RUNS.index("bits-a")], sum(x) / sum(y)
                )
                self.assertAlmostEqual(r["speed"], item["us"]["rows32"] / item["us"][k])

    def test_contract(self):
        row = self.rows["p32768_panels64"]
        orig = row["params"]
        self.assertEqual(orig["panel_bytes"], 4194304)
        for k, v in {
            "tokens": 8192,
            "symbol": "prompt_heads",
            "mode": "repack",
            "panel_bytes": 0,
            "input_sha256": "0" * 64,
            "reference_sha256": a.INPUTS["p8195"]["reference_sha256"],
        }.items():
            row["params"] = orig | {k: v}
            with self.subTest(field=k), self.assertRaises(ValueError):
                a.verify(self.data, False)
        row["params"] = orig
        row["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            a.verify(self.data, False)


if __name__ == "__main__":
    unittest.main()
