"""Reject stale reference bytes, inconsistent job counts and graph fallbacks."""

import json
import unittest

import check_hf_expert_jobs as audit


class TestExpertJobs(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.case = next(r for r in self.rows if r["workload"] == "g512_common_ranked")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 12)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["g256_common_original"]
        self.reject()

    def test_shape(self):
        self.case["params"]["tokens"] -= 1
        self.reject()

    def test_size(self):
        self.case["params"]["output_elements"] -= 1
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_schedule(self):
        self.case["params"]["ranked"] = False
        self.reject()

    def test_jobs(self):
        self.case["params"]["jobs"] -= 4
        self.reject()

    def test_rows(self):
        self.case["params"]["slots"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
