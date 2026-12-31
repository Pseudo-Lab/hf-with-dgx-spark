"""Verify the focus CLI accepts exactly the captured workload pairs."""

import json
import unittest

import check_hf_focus as audit


class Selectors(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.table = self.data["rows"]["bits-a"]["lowbit"]

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_verified(self):
        self.assertEqual(len(audit.verify(self.data, False)), 24)

    def test_repeated(self):
        self.table.append(self.table[0])
        self.reject()

    def test_omitted(self):
        self.table.pop()
        self.reject()

    def test_scope(self):
        self.table[0]["workload"] += "extra"
        self.reject()

    def test_shape(self):
        self.table[0]["params"]["input_sha256"] = "0" * 64
        self.reject()

    def test_eager(self):
        self.table[0]["timing_mode"] = "eager"
        self.reject()

    def test_boolean(self):
        self.table[0]["verified"] = 1
        self.reject()

    def test_bad_patch(self):
        self.data["metadata"]["patches"]["focus"] = "0" * 64
        self.reject()

    def test_warps(self):
        r = next(
            r
            for r in self.data["rows"]["focus-b"]["attention"]
            if r["workload"].endswith("_striped")
        )
        r["params"]["warps"] = 16
        self.reject()

    def test_samples(self):
        self.table[0]["ref_device_samples_ms"][0] = 0
        self.reject()

    def test_median(self):
        self.table[0]["device_median_ms"] *= 2
        self.reject()

    def test_packages(self):
        self.data["rows"]["bits-b"].pop("attention")
        self.reject()


if __name__ == "__main__":
    unittest.main()
