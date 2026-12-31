"""Reject stale reference bytes, lost projections and graph fallbacks."""

import json
import unittest

import check_hf_prompt_tiles as audit


class TestPrompts(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.projection = next(r for r in self.rows if r["workload"] == "up_all_staged")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 24)
        self.rows.pop()
        self.reject()

    def test_source(self):
        self.projection["params"]["input_sha256"] = audit.INPUTS["down_all"][2]
        self.reject()

    def test_shape(self):
        self.projection["params"]["rows"] -= 1
        self.reject()

    def test_reuse(self):
        self.projection["params"]["staged"] = 1
        self.reject()

    def test_benchmark(self):
        self.projection["timing_mode"] = "eager"
        self.reject()

    def test_routes(self):
        self.projection["params"]["experts"] -= 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
