"""Guard both the workload list and the paired CUDA timings."""

import copy
import unittest

import check_hf_consistency as audit


class TestTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.release.read(audit.REPORT)

    def test_pairs(self):
        pairs = audit.verify(self.data, False)
        self.assertEqual(len(pairs), 72)
        for row in pairs.values():
            self.assertEqual(len(row["ratios"]), 4)
            self.assertGreater(row["ratio"], 0)

    def test_tables(self):
        pairs = audit.verify(self.data, False)
        report = audit.table(pairs)
        self.assertIn("| 합계 | 72 |", report)
        self.assertIn("NarrowINT8.output1_narrow", report)
        self.assertEqual(report, audit.table(dict(reversed(pairs.items()))))
        audit.check_table(pairs, report)
        for bad in (report.replace("72 |", "71 |", 1), report + "\\n" + report, ""):
            self.assertRaises(ValueError, audit.check_table, pairs, bad)

    def test_missing(self):
        d = copy.deepcopy(self.data)
        d["rows"]["bits-b"]["lowbit"].pop()
        with self.assertRaises(ValueError):
            audit.verify(d, False)

    def test_run(self):
        for key, value in (
            ("kernel_sha", "0123456"),
            ("iterations", 3),
            ("verified", False),
            ("timing_mode", "eager"),
            ("device_samples_ms", [2.3] * 25),
            ("params", {}),
        ):
            with self.subTest(key=key):
                d = copy.deepcopy(self.data)
                d["rows"]["focus-a"]["attention"][0][key] = value
                with self.assertRaises(ValueError):
                    audit.verify(d, False)


if __name__ == "__main__":
    unittest.main()
