import json
import unittest

import audit
import check


class TestSuffix(unittest.TestCase):
    def test_missing_failure(self):
        report = json.loads(audit.REPORT.read_bytes())
        self.assertEqual(audit.verify(report), 195)
        cli = report["cli"]
        cli["release-patched"]["cases"]["broken"] = cli["release"]["cases"]["broken"]
        with self.assertRaises(ValueError):
            audit.verify(report)

    def test_repeated_prefix(self):
        data = check.source("broken")
        self.assertIn(b"benchmark_benchmark_decode", data)
        self.assertNotIn(b"benchmark_benchmark_decode", check.source("control-broken"))
        self.assertNotIn(b"self.out[7:]", check.source("clean"))
        value = check.capture(
            data, 1, "", "Probe rows=8\nVerification failed for benchmark_decode"
        )
        self.assertEqual(value, check.expected("broken", True))
        self.assertNotEqual(value, check.expected("broken", False))

    def test_lost_inventory(self):
        report = json.loads(audit.REPORT.read_bytes())
        report["packages"]["gb10-qwen4-attention"]["names"].pop()
        with self.assertRaises(ValueError):
            audit.verify(report)


if __name__ == "__main__":
    unittest.main()
