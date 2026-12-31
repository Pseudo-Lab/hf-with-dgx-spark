"""Reject stale reference bytes, inconsistent projection shapes and graph fallbacks."""

import json
import unittest

import check_hf_narrow_int8 as audit


class TestNarrowINT8(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.case = next(r for r in self.rows if r["workload"] == "joint8_narrow")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 48)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["output2_original"]
        self.reject()

    def test_shape(self):
        self.case["params"]["positions"] -= 1
        self.reject()

    def test_planes(self):
        self.case["params"]["output_elements"] -= 1
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_width(self):
        self.case["params"]["output_width"] -= 4
        self.reject()

    def test_schedule(self):
        self.case["params"]["narrow"] = False
        self.reject()


if __name__ == "__main__":
    unittest.main()
