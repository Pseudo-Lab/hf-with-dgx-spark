"""Reject stale reference bytes, inconsistent expert counts and graph fallbacks."""

import json
import unittest

import check_hf_expert_prefill as audit


class TestPrefillExperts(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.case = next(r for r in self.rows if r["workload"] == "p8195_staged")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 10)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["p38_original"]
        self.reject()

    def test_shape(self):
        self.case["params"]["tokens"] -= 1
        self.reject()

    def test_planes(self):
        self.case["params"]["output_elements"] -= 1
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "cuda_graph"
        self.reject()

    def test_schedule(self):
        self.case["params"]["staged"] = False
        self.reject()

    def test_experts(self):
        self.case["params"]["experts"] -= 4
        self.reject()

    def test_rows(self):
        self.case["params"]["rows"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
