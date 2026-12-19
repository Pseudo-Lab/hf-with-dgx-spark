"""Reject a wrong row count, stale binary or graph fallback without CUDA."""

import unittest

import check_hf_embeddings as audit


class Reject(unittest.TestCase):
    def test_cli(self):
        expected = audit.parameters()
        self.assertEqual(len(expected), 10)
        for name, params in expected.items():
            family, workload = name.split(".")
            row = {
                **audit.DEVICE,
                "benchmark": family,
                "workload": workload,
                "params": params,
                "kernel_sha": audit.KERNEL[:7],
                "wall_speedup": 1.0,
                "device_speedup": 1.0,
            }
            for key in audit.base.TIMERS:
                row[key + "_samples_ms"] = [1.0] * 17
                row[key + "_median_ms"] = 1.0
            self.assertEqual(audit.extract(row)[0], name)
            for key, value in (
                ("params", {**params, "rows": 0}),
                ("params", {**params, "edges": int(params["edges"])}),
                ("kernel_sha", ""),
                ("verified", 1),
                ("warmup", 6),
                ("benchmark_sha", "0" * 64),
                ("device_median_ms", 0.9),
                ("ref_wall_samples_ms", []),
                ("wall_speedup", 1.001),
            ):
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    audit.extract({**row, key: value})

    def test_partial(self):
        with self.assertRaises(ValueError):
            audit.verify_modes({key: "eager" for key in audit.parameters()})


if __name__ == "__main__":
    unittest.main()
