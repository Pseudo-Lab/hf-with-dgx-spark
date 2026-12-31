"""Reject stale reference bytes, inconsistent prompt sizes and graph fallbacks."""

import json
import unittest

import check_hf_paired_qsa as audit


class TestPairedQSA(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["attention"]
        self.case = next(r for r in self.rows if r["workload"] == "pair6144")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 16)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["single4111"]
        self.reject()

    def test_shape(self):
        self.case["params"]["keys"] -= 1
        self.reject()

    def test_planes(self):
        self.case["params"]["output_elements"] -= 1
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_grid_pairs(self):
        self.case["params"]["grid_pairs"] -= 4
        self.reject()

    def test_ctas(self):
        self.case["params"]["tile_launches"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
