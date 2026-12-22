"""Reject stale reference bytes, inconsistent path lengths and graph fallbacks."""

import json
import unittest

import check_hf_leaf_delta as audit


class TestLeafDelta(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["attention"]
        self.case = next(r for r in self.rows if r["workload"] == "fork42")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 16)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["split32"]
        self.reject()

    def test_shape(self):
        self.case["params"]["stem"] -= 1
        self.reject()

    def test_planes(self):
        self.case["params"]["transition_words"] -= 1
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_launches(self):
        self.case["params"]["launches"] -= 4
        self.reject()

    def test_ctas(self):
        self.case["params"]["steps"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
