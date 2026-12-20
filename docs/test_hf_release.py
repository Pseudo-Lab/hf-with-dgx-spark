"""Registration, sample, alias-protection and graph-fallback regressions for the HF release."""

import copy
import json
import unittest

import check_hf_release as audit


class HFRelease(unittest.TestCase):
    def test_checkout(self):
        audit.confirm(False)
        with self.assertRaises(ValueError):
            json.loads('{"case":1,"case":2}', object_pairs_hook=audit.unique)

    def test_import(self):
        package = "gb10-binary-draft"
        entry = {
            **audit.HOST,
            "kernel_sha": audit.COMMIT[:7],
            "benchmark_sha": audit.SCRIPTS[package],
            "benchmark": "DraftCohort",
            "workload": "test",
            "verified": True,
            "timing_mode": "cuda_graph",
            "iterations": 3,
            "warmup": 1,
            "wall_mean_ms": 0.2,
            "kernels_version": audit.DEVICES["kernels_version"],
            "revision": "local",
            "params": {"rows": 2},
        }
        for col in ("device", "ref_device"):
            entry[col + "_samples_ms"] = [0.2, 0.1, 0.3]
            entry[col + "_median_ms"] = 0.2

        def check(r, mirror=None):
            text = json.dumps(r)
            return audit.normalize(
                text,
                text if mirror is None else mirror,
                "exact",
                package,
                {"DraftCohort.test": "cuda_graph"},
            )

        self.assertEqual(len(check(entry)), 1)
        for key, bad in (
            ("verified", 1),
            ("verified", False),
            ("warmup", True),
            ("kernels_version", "0.19.1"),
            ("iterations", 2),
            ("timing_mode", "eager"),
            ("device_samples_ms", [0.2, 0.1, 0]),
            ("ref_device_median_ms", 0.1),
            ("benchmark_sha", ""),
            ("kernel_sha", ""),
            ("gpu", "other"),
            ("wall_mean_ms", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**entry, key: bad})
        with self.assertRaises(ValueError):
            check(entry, json.dumps({**entry, "params": {}}))

    @unittest.skipUnless(audit.REPORT.exists(), "no saved release")
    def test_release(self):
        data = audit.read(audit.REPORT)
        self.assertEqual(audit.verify(data)["exact"], {"verified": 493, "graphs": 463})
        pack = "gb10-qwen4-lowbit"
        name = next(k for k, v in data["methods"][pack].items() if v == "cuda_graph")
        for key, value in (
            ("mode", "eager"),
            ("params_sha256", "a" * 64),
            ("verified", 1),
            ("device_ms", [0.1, 0.2]),
            ("params_sha256", None),
            ("ref_device_ms", None),
        ):
            changed = copy.deepcopy(data)
            changed["records"]["exact"][pack][name][key] = value
            with self.assertRaises(ValueError):
                audit.verify(changed)
        for client in ("exact", "stock", "stable"):
            changed = copy.deepcopy(data)
            del changed["records"][client][pack][name]
            with (
                self.subTest(client=client),
                self.assertRaisesRegex(ValueError, "Unexpected workload set"),
            ):
                audit.verify(changed)
            changed = copy.deepcopy(data)
            del changed["records"][client][pack][name]["verified"]
            with self.subTest(client=client), self.assertRaises(ValueError):
                audit.verify(changed)


if __name__ == "__main__":
    unittest.main()
