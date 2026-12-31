"""Reject stale reference bytes, inconsistent prompt sizes and graph fallbacks."""

import json
import unittest

import check_hf_prompt_mixer as audit


class TestPromptMixer(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.case = next(r for r in self.rows if r["workload"] == "p17475")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 8)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.case["params"]["input_sha256"] = audit.INPUTS["p514"]
        self.reject()

    def test_shape(self):
        self.case["params"]["tokens"] -= 1
        self.reject()

    def test_inject(self):
        self.case["params"]["inject"] = False
        self.reject()

    def test_benchmark(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_tile(self):
        self.case["params"]["tile"] = 64
        self.reject()

    def test_width(self):
        self.case["params"]["width"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
