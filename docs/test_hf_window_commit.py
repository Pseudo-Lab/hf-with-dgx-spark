"""Reject stale reference bytes, inconsistent prefix lengths and graph fallbacks."""

import json
import unittest

import check_hf_window_commit as audit


class TestWindowCommit(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["attention"]
        self.case = next(r for r in self.rows if r["workload"] == "w3_c4_buffered")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 8)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["4"]
        self.reject()

    def test_shape(self):
        self.case["params"]["rows"] -= 1
        self.reject()

    def test_reuse(self):
        self.case["params"]["limit"] = True
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_schedule(self):
        self.case["params"]["takes"][3] -= 1
        self.reject()

    def test_state(self):
        self.case["params"]["state_words"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
