"""Check that a missing or partial report cannot masquerade as a collision."""

import json
import unittest

import check


class TestNames(unittest.TestCase):
    @staticmethod
    def run_case(case, rc, output, *, patched=False, missing=False, diagnostic=False):
        log = "Running benchmark_a.py...\n"
        if not missing:
            log += "Running benchmark_b.py...\n"
        if diagnostic:
            log += check.ERROR + "\n"
        return check.validate(case, patched, "digest", 2, rc, output, log)

    def test_explicit_error(self):
        self.assertEqual(
            self.run_case("ab", 1, "", patched=True, diagnostic=True), "rejected"
        )
        for rc, output, missing, message in (
            (1, "", True, True),
            (1, "{}", False, True),
            (0, "", False, True),
            (1, "", False, False),
        ):
            with self.assertRaises(ValueError):
                self.run_case(
                    "ab", rc, output, patched=True, missing=missing, diagnostic=message
                )

    def test_original(self):
        report = {
            "benchmark": "Panel",
            "workload": "rows",
            "params": {"rows": 2},
            "verified": True,
            "iterations": 2,
            "warmup": 1,
            "kernel_sha": "179a4d4",
            "benchmark_sha": "digest",
        }
        lines = json.dumps(report)
        self.assertEqual(self.run_case("ab", 0, lines), [["Panel.rows", True]])
        for override in (
            {"params": {"rows": 1}},
            {"verified": 1},
            {"benchmark_sha": "x"},
            {"kernel_sha": "x"},
            {"iterations": 2.0},
        ):
            with self.assertRaises(ValueError):
                self.run_case("ab", 0, json.dumps(report | override))
        with self.assertRaises(ValueError):
            self.run_case("ba", 0, lines)
        with self.assertRaises(ValueError):
            self.run_case("rename-class", 0, lines)


if __name__ == "__main__":
    unittest.main()
