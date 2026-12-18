"""Failure checks for typed results and genuine CLI rejections. Standard library only."""

import json
import unittest

import check


def valid():
    return {
        "benchmark": "Shape",
        "workload": "copy",
        "kernel_sha": check.ASSETS["torch-universal/__init__.py"][:7],
        "benchmark_sha": check.ASSETS["benchmarks/benchmark.py"],
        "params": {"case": "empty", "cols": 4},
        "iterations": 2,
        "warmup": 1,
        "verified": True,
        "torch_version": "2.14.1+cu130",
        "gpu": "NVIDIA GB10",
        "backend": "CUDA 13.0",
    }


class Decisions(unittest.TestCase):
    def test_read_success(self):
        row = valid()
        log = "  Running Shape on cuda\n"

        def parse(r):
            return check.check(
                "empty", False, 0, json.dumps(r), log, device="cuda", release=False
            )

        self.assertEqual(parse(row), "false pass")
        for name, v in (
            ("verified", 1),
            ("verified", False),
            ("iterations", 1),
            ("warmup", 2),
            ("backend", "CPU"),
            ("gpu", "GPU"),
            ("benchmark", "other"),
            ("torch_version", "wrong"),
            ("params", {}),
            ("kernel_sha", "other"),
            ("benchmark_sha", "wrong"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse(row | {name: v})
        with self.assertRaises(ValueError):
            check.check("empty", True, 0, json.dumps(row), log)

    def test_real_failure(self):
        expected = "Verification failed for copy"
        self.assertEqual(check.check("missing", True, 1, "", expected), "rejected")
        for code, out, err in (
            (1, "", "could not load kernel"),
            (2, "", expected),
            (1, "{}", expected),
            (1, "", "unexpected " + expected),
        ):
            with self.assertRaises(ValueError):
                check.check("different", False, code, out, err)

    def test_wrong_outcome(self):
        self.assertEqual(check.outcome("different", False), "rejected")
        self.assertEqual(check.outcome("missing", False), "false pass")
        self.assertEqual(check.outcome("empty", True), "rejected")
        self.assertEqual(check.outcome("correct", True), "verified")
        self.assertEqual(check.outcome("close", True), "verified")
        self.assertEqual(check.outcome("close", False), "verified")
        self.assertEqual(check.outcome("squeeze", False), "false pass")
        self.assertEqual(check.outcome("squeeze", True), "rejected")
        with self.assertRaises(ValueError):
            check.outcome("typo", True)

    def test_wrong_saved_matrix(self):
        with self.assertRaises(ValueError):
            check.verify({"runs": {}})

    def test_all_sources(self):
        check.sources()


if __name__ == "__main__":
    unittest.main()
