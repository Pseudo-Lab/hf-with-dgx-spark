"""Reject incomplete, eager-fallback and mislabeled HF scan runs offline."""

import unittest
from copy import deepcopy

from check_hf_scan import suite as scan
from hf_cli_suite import TIMERS, timers


def record(suite=scan):
    data = []
    for name, mode in suite.modes.items():
        bench, tag = name.split(".")
        row = {
            **suite.environment,
            "benchmark": bench,
            "workload": tag,
            "params": suite.params.get(name),
            "kernel_sha": suite.commit[:7],
            "timing_mode": mode,
        }
        for timer in TIMERS:
            level = 2.0 if timer.startswith("ref_") else 1.0
            row[timer + "_samples_ms"] = [level] * 25
            row[timer + "_median_ms"] = level
        row.update(wall_speedup=2.0, device_speedup=2.0)
        data.append(row)
    return data


def eager(suite=scan):
    return {
        "machineInfo": {
            "gpu": "NVIDIA GB10",
            "backend": "CUDA 13.0",
            "pytorchVersion": "2.14.1+cu130",
        },
        "benchmarkScriptSha": suite.benchmark,
        "kernelCommitSha": suite.commit[:7],
        "results": [
            {
                "workload": name,
                "verified": True,
                "timingResults": {
                    "min_ms": 1,
                    "mean_ms": 2,
                    "max_ms": 3,
                    "iterations": 25,
                },
            }
            for name in suite.modes
        ],
    }


class CliChecks(unittest.TestCase):
    def test_all_cases(self):
        out = scan.normalize(record())
        self.assertEqual(len(out), 22)
        self.assertEqual(sum(name.startswith("Qwen4DeltaScan.") for name in out), 3)
        for rows in (record()[:-1], record() + record()[-1:]):
            with self.assertRaises(ValueError):
                scan.normalize(rows)

    def test_changed_runner(self):
        rows = record()
        i = next(
            i for i, row in enumerate(rows) if row["benchmark"] == "Qwen4DeltaScan"
        )
        for k, v in (
            ("kernel_sha", ""),
            ("timing_mode", "eager"),
            ("device_speedup", 2.1),
            ("verified", 1),
            ("warmup", 2),
            ("params", {"tokens": 256}),
            ("ref_device_median_ms", 1.001),
            ("benchmark_sha", "a" * 64),
        ):
            modified = deepcopy(rows)
            modified[i][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                scan.normalize(modified)

    def test_clocks(self):
        times = {k: [1] * 25 for k in TIMERS}
        for missing in ([], [1.0, 2.0], [float("inf")] * 25, [-1] * 25, [False] * 25):
            with self.assertRaises(ValueError):
                timers(times | {"wall": missing})
        with self.assertRaises(ValueError):
            timers({})

    def test_eager(self):
        self.assertEqual(scan.stable(eager()).keys(), scan.modes.keys())
        for k, v in (
            ("benchmarkScriptSha", ""),
            ("kernelCommitSha", scan.commit[:6]),
            ("results", eager()["results"][:-1]),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                scan.stable(eager() | {k: v})
        for k, v in (("mean_ms", True), ("max_ms", 1), ("iterations", 24)):
            data = eager()
            data["results"][0]["timingResults"][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                scan.stable(data)


if __name__ == "__main__":
    unittest.main()
