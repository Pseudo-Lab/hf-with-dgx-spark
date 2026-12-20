"""Reject a swapped policy, entry, input, working set or timing mode."""

import json
import unittest

import check_hf_sign_decode as audit


class TestSignDecode(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}
        self.case = self.rows["up3_rotate_token"]

    def reject(self):
        self.assertRaises(ValueError, audit.verify, self.data, False)

    def test_rates(self):
        audit.verify(self.data, False)
        values = audit.comparisons(self.data)
        self.assertEqual(len(values), 8)
        for case, row in values.items():
            self.assertEqual(len(row["paired"]), 4)
            self.assertEqual(row["wins"], sum(x > 1 for x, y in row["paired"]))
            self.assertEqual(row["best"], sum(min(x, y) > 1 for x, y in row["paired"]))
            token = self.rows[case + "_token"]["device_samples_ms"]
            for i, p in enumerate(audit.POLICIES[:2]):
                a = self.rows[case + "_" + p]["device_samples_ms"]
                self.assertAlmostEqual(row["paired"][1][i], sum(a) / sum(token))

    def test_source(self):
        original = self.case["params"]
        for k, value in {
            "groups": 1,
            "bytes": 512,
            "bits": 2,
            "up": False,
            "inputs_sha256": audit.INPUTS["down3_repeat"]["inputs_sha256"],
            "reference_sha256": audit.INPUTS["up2_rotate"]["reference_sha256"],
            "entry": "sign128_31_up",
            "policy": "stream",
        }.items():
            with self.subTest(k=k):
                self.case["params"] = {**original, k: value}
                self.reject()
        self.case["params"] = original

    def test_capture(self):
        self.case["timing_mode"] = "eager"
        self.reject()

    def test_missing(self):
        self.data["rows"]["bits-b"]["lowbit"].pop()
        self.reject()


if __name__ == "__main__":
    unittest.main()
