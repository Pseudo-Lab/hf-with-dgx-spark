"""Reject different inputs or states, outputs, shapes, dispatch and eager timing."""

import json
import unittest

import check_hf_head_scan as audit


class TestHeadScan(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["attention"]
        self.case = next(r for r in self.rows if r["workload"] == "p8154_heads")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 10)
        self.rows.pop()
        self.reject()

    def test_comparisons(self):
        audit.verify(self.data, False)
        for shape, row in audit.comparisons(self.data).items():
            original = next(r for r in self.rows if r["workload"] == shape + "_slice")
            heads = next(r for r in self.rows if r["workload"] == shape + "_heads")
            self.assertEqual(len(row["paired_ratios"]), 4)
            self.assertAlmostEqual(
                row["paired_ratios"][1],
                sum(original["device_samples_ms"]) / sum(heads["device_samples_ms"]),
            )
            self.assertEqual(row["wins"], sum(x > 1 for x in row["paired_ratios"]))

    def test_source(self):
        for key in (
            "inputs_sha256",
            "reference_sha256",
            "state_sha256",
            "symbol",
            "tokens",
        ):
            with self.subTest(key=key):
                p = self.case["params"]
                actual = p[key]
                p[key] = (
                    actual + 1
                    if isinstance(actual, int)
                    else "delta_scan"
                    if key == "symbol"
                    else audit.INPUTS["p256"][key]
                )
                self.reject()
                p[key] = actual

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()


if __name__ == "__main__":
    unittest.main()
