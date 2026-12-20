"""Reject missing verification, hidden speedups, timing errors and mixed packages."""

import json
import unittest
from copy import deepcopy

import check as c


class Clocks(unittest.TestCase):
    def test_sample_contract(self):
        row = {}
        for k in c.TIMERS:
            for field in c.METRICS:
                row[k + "_" + field] = None
            if k.startswith("ref_"):
                continue
            row[k + "_speedup"] = None
            for field, v in c.stats([1.0, 1.0, 1.5, 1.0, 3.0], 5).items():
                row[k + "_" + field] = v
        c.metrics(row, True, 5)
        for k, bad in [
            ("wall_speedup", 1),
            ("ref_wall_outliers", 0),
            ("ref_device_samples_ms", []),
            ("device_samples_ms", [True] * 5),
            ("wall_samples_ms", [float("nan")] * 5),
            ("wall_std_ms", 0.0),
            ("device_median_ms", 1.1),
            ("wall_mean_ms", -1.0),
        ]:
            self.assertRaises(ValueError, c.metrics, {**row, k: bad}, True, 5)

    def test_cpu(self):
        ok = {"checked": True, "missing": None}
        ctrl = {"control": {"calls": 4, "verified": ok}}
        record = {
            **ctrl,
            "broken": {"calls": 1, "failed": "checked"},
            "skip": {"calls": 1, "verified": ok},
        }
        good = {"stock": ctrl, **dict.fromkeys(c.RUNNERS, record)}
        c.verify_cpu(good)
        for name, broken in (
            ("control", {"calls": 3, "verified": ok}),
            ("skip", {"calls": True, "verified": ok}),
            ("skip", {"calls": 1, "verified": {"checked": True, "missing": False}}),
            ("broken", {"calls": 1, "failed": None}),
        ):
            self.assertRaises(
                ValueError, c.verify_cpu, {**good, "paired": {**record, name: broken}}
            )

    def test_clocks(self):
        starts = [
            (key, f"Sun Dec 20 11:11:{i:02d} UTC 2026")
            for i, key in enumerate((*c.cli.RUNS, c.qsa.KERNEL))
        ]
        self.assertEqual(c.durations(starts), [1] * 4)
        self.assertRaises(ValueError, c.durations, starts[::-1])
        self.assertRaises(
            ValueError, c.durations, [*starts[:-1], (c.qsa.KERNEL, starts[-2][1])]
        )

    @unittest.skipUnless(c.REPORT.is_file(), "Recorded run required")
    def test_records(self):
        d = json.loads(c.REPORT.read_text())
        base = json.loads(c.qsa.REPORT.read_text())
        c.verify(d, base, False)
        for group, run, k, bad in [
            ("experts", "paired-skip", "verified", False),
            ("experts", "time-clock", "timing_mode", "cuda_graph"),
            ("experts", "time-skip", "timing_mode", "eager"),
            ("experts", "time-skip", "cli_verifications", 2),
            ("experts", "time-clock", "cli_verifications", 1),
            ("experts", "paired-clock", "cli_verifications", 15),
            ("experts", "time-skip", "workload", "unknown"),
            ("experts", "time-clock", "kernels_version", "0.19.1"),
            ("attention", "bits-a", "ref_wall_min_ms", 0),
            ("attention", "focus-a", "device_speedup", 1.0),
            ("attention", "bits-b", "benchmark_sha", ""),
            ("attention", "focus-b", "inputs_sha256", "0" * 64),
        ]:
            case = deepcopy(d)
            row = case[group][run][0]
            target = row if k in row else row["params"]
            target[k] = bad
            self.assertRaises(ValueError, c.verify, case, base, False)


if __name__ == "__main__":
    unittest.main()
