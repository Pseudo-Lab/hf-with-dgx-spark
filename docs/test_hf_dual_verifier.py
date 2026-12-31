"""Reject unlike inputs, pressure patterns, outputs or dispatch methods."""

import json
import unittest

import check_hf_dual_verifier as audit


class TestDualVerifier(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        audit.verify(self.data, False)
        values = audit.comparisons(self.data)
        self.assertEqual(len(values), 9)
        for case, row in values.items():
            self.assertEqual(len(row["paired"]), 4)
            self.assertEqual(row["wins"], sum(x > 1 for x in row["paired"]))
            group = self.rows[case + "_group"]["device_samples_ms"]
            single = self.rows[case + "_separate"]["device_samples_ms"]
            self.assertAlmostEqual(row["paired"][1], sum(single) / sum(group))
        self.assertEqual(values["dual84_n16_s0"]["live"], 1 / 8)
        self.assertEqual(values["dual84_n2_s4"]["live"], 3 / 4)

    def test_schedule(self):
        for n in (2, 8, 16):
            codes = audit.scales(n)
            self.assertEqual(len(codes), 8 * n * 24)
            self.assertEqual(codes[0], (19741 + 8) % 256)
            self.assertEqual(set(codes), set(range(256)))

    def test_source(self):
        row = self.rows["dual84_n16_s0_group"]
        original = row["params"]
        for k, value in {
            "group": False,
            "n": 8,
            "stride": 8,
            "jobs": 8,
            "projection_bytes": 122,
            "scale_bytes": 2048,
            "bank_bytes": 4096,
            "banks_sha256": "2" * 64,
            "scales_sha256": "1" * 64,
            "source_sha256": original["inputs_sha256"],
            "inputs_sha256": audit.INPUTS["dual84_n2_s4"]["inputs_sha256"],
            "reference_sha256": audit.INPUTS["dual84_n16_s4"]["reference_sha256"],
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
