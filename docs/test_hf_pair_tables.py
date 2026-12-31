"""The CLI must measure both stores on the exact same BF16 inputs."""

import json
import unittest

import check_hf_pair_tables as audit


class TableTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = self.data["rows"]["bits-a"]["lowbit"]
        self.projection = next(r for r in self.rows if r["workload"] == "up2_pair")

    def reject(self):
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)

    def test_count(self):
        self.assertEqual(len(audit.verify(self.data, False)), 20)

    def test_source(self):
        self.projection["params"]["source_sha256"] = "0" * 64
        self.reject()

    def test_table(self):
        self.projection["params"]["input_sha256"] = audit.ENCODED["down2"]
        self.reject()

    def test_shape(self):
        self.projection["params"]["bytes"] += 1
        self.reject()

    def test_flags(self):
        self.projection["params"]["pairs"] = 1
        self.reject()

    def test_duplicate(self):
        self.rows.append(self.projection)
        self.reject()

    def test_missing_reference(self):
        self.rows.remove(self.projection)
        self.reject()

    def test_failed_reference(self):
        self.projection["verified"] = False
        self.reject()


if __name__ == "__main__":
    unittest.main()
