import json
import unittest

import check_hf_shapes as check


class Packages(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(check.REPORT.read_text())
        self.packages = self.data["packages"]

    def test_all(self):
        counts = check.verify(self.data, False)
        self.assertEqual(sorted(x[0] for x in counts.values()), [2, 22, 36, 107])

    def test_workload(self):
        rows = self.packages["gb10-rmsnorm-gated"]
        rows[0] = rows[1]
        self.assertRaises(ValueError, check.verify, self.data, False)

    def test_flag(self):
        self.packages["gb10-binary-draft"][0]["verified"] = 1
        self.assertRaises(ValueError, check.verify, self.data, False)

    def test_mode(self):
        row = next(
            row
            for row in self.packages["gb10-qwen4-attention"]
            if row["timing_mode"] == "cuda_graph"
        )
        row["timing_mode"] = "eager"
        self.assertRaises(ValueError, check.verify, self.data, False)

    def test_sample(self):
        self.packages["gb10-qwen4-lowbit"][0]["wall_samples_ms"].pop()
        self.assertRaises(ValueError, check.verify, self.data, False)

    def test_cli(self):
        self.data["metadata"]["runner"] = "0" * 64
        self.assertRaises(ValueError, check.verify, self.data, False)


if __name__ == "__main__":
    unittest.main()
