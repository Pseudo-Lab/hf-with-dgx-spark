"""Require all workload sizes, both clocks, exact checks and CUDA graph replay."""

import unittest
from copy import deepcopy

import check_hf_draft as check


def record():
    data = []
    for name, params in check.workloads().items():
        bench, tag = name.split(".")
        row = {
            **check.DEVICES,
            "benchmark": bench,
            "workload": tag,
            "params": params,
            "kernel_sha": check.KERNEL[:7],
            "timing_mode": "eager" if params is None else "cuda_graph",
        }
        for timer in check.TIMERS:
            level = 2.0 if timer.startswith("ref_") else 1.0
            row[timer + "_samples_ms"] = [level] * 17
            row[timer + "_median_ms"] = level
        row.update(wall_speedup=2.0, device_speedup=2.0)
        data.append(row)
    return data


class Reject(unittest.TestCase):
    def test_all_cases(self):
        self.assertEqual(len(check.normalize(record())), 22)
        for rows in (record()[:-1], record() + record()[-1:]):
            with self.assertRaises(ValueError):
                check.normalize(rows)

    def test_changed_runner(self):
        rows = record()
        for k, v in (
            ("kernel_sha", ""),
            ("timing_mode", "eager"),
            ("wall_speedup", 2.1),
            ("verified", 1),
            ("warmup", 2),
            ("params", None),
            ("device_median_ms", 1.001),
            ("benchmark_sha", "a" * 64),
        ):
            modified = deepcopy(rows)
            modified[-1][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                check.normalize(modified)

    def test_clock(self):
        times = {k: [1] * 17 for k in check.TIMERS}
        for missing in ([], [1.0, 2.0], [float("inf")] * 17, [-1] * 17, [False] * 17):
            with self.assertRaises(ValueError):
                check.timers(times | {"wall": missing})
        with self.assertRaises(ValueError):
            check.timers({})


if __name__ == "__main__":
    unittest.main()
