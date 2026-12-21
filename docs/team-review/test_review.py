"""Check the recorded single-case FA4 replay and the GDN review patch offline."""

import hashlib
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class TestReview(unittest.TestCase):
    def test_smoke(self):
        data = (HERE / "flash-gb10.json").read_bytes()
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "411fa10e88236e09b1a65e84fc337a315bdcf6bf8fd3f433ed879883ae9a521e",
        )
        record = json.loads(data)
        self.assertTrue(record["complete"] and record["correctness_only"])
        self.assertFalse(record["allow_unsafe_asymmetric"] or record["skipped_cases"])
        self.assertEqual(
            [record[k] for k in ("gpu", "torch", "mode", "seed", "case_count")],
            ["NVIDIA GB10", "2.14.1+cu130", "eager", 6611, 1],
        )
        (case,) = record["cases"]
        self.assertEqual(case["id"], "b8cb1872ce32a5bf")
        self.assertEqual(case["shape"], [1, 64, 4096, 8, 8, 64, 64])
        self.assertEqual(case["dtype"], "bf16")
        self.assertEqual(case["mask"], "dense")
        methods = {f"tile_{m}x{n}" for m in (64, 128) for n in (32, 64, 128)}
        self.assertEqual(set(case["results"]), methods | {"hf_stock", "dao_full"})
        for name, r in case["results"].items():
            with self.subTest(name=name):
                self.assertEqual(r["status"], "ok")
                self.assertEqual(r["us"], [])
                self.assertEqual(r["graph_depth"], 3)
                self.assertEqual(
                    r["output_relative_l2"], r["replay_output_relative_l2"]
                )
                for key in (
                    "native_output_relative_l2",
                    "mode_output_relative_l2",
                    "replay_output_relative_l2",
                ):
                    self.assertTrue(math.isfinite(r[key]) and 0 <= r[key] < 0.008)
                self.assertTrue(0 <= r["native_lse_max_abs"] < 0.03)

    def test_suggested_patch(self):
        content = (HERE / "prefill.diff").read_bytes()
        self.assertEqual(
            hashlib.sha256(content).hexdigest(),
            "1492d54f848c4154a178fadf880da80c826d76bbb934e80352b9d1e899960891",
        )
        self.assertEqual(
            [s for s in content.splitlines() if s.startswith(b"+++ ")],
            [b"+++ b/kernels/qwen35-gdn-gb10/time_gdn_prefill.py"],
        )


if __name__ == "__main__":
    unittest.main()
