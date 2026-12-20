"""Reject unlike inputs, preparation settings, outputs or dispatch methods."""

import json
import unittest

import check_hf_vocab_panel as audit


class TestVocabPanel(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        audit.verify(self.data, False)
        values = audit.comparisons(self.data)
        self.assertEqual(len(values), 2)
        for case, row in values.items():
            self.assertEqual(len(row["paired"]), 4)
            self.assertEqual(row["wins"], sum(x > 1 for x in row["paired"]))
            group = self.rows[case + "_prepared"]["device_samples_ms"]
            single = self.rows[case + "_packed"]["device_samples_ms"]
            self.assertAlmostEqual(row["paired"][1], sum(single) / sum(group))

    def test_source(self):
        row = self.rows["w4_prepared"]
        original = row["params"]
        for k, value in {
            "prepared": False,
            "positions": 16,
            "input_width": 512,
            "output_width": 2560,
            "prepared_bytes": 122,
            "inputs_sha256": audit.INPUTS["lossless"]["inputs_sha256"],
            "reference_sha256": audit.INPUTS["lossless"]["reference_sha256"],
        }.items():
            row["params"] = original | {k: value}
            with self.assertRaises(ValueError):
                audit.verify(self.data, False)
        row["params"] = original
        row["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)


if __name__ == "__main__":
    unittest.main()
