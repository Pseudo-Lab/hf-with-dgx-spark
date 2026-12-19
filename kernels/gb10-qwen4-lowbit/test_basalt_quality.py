"""Offline guards for complete public Qwen4 quality records."""

import math
import unittest
from unittest.mock import patch

import basalt_quality_check as check


def row(tag, i, n, agree):
    k = f"lane{tag[-1]}5_batch"
    lanes = (
        {"lane_jobs": 40, k + "_up": 40, k + "_down": 40}
        if tag in ("packed2", "packed3")
        else {}
    )
    return {
        "bf16": "a" * 64,
        "index": i,
        "tokens": n + 2,
        "entries": 2 * n,
        "answers": n,
        "targets": n,
        "lanes": lanes,
        "top1": agree,
        "top1_with_ties": n,
        "below_floor": 1,
        "target_recovered": 1,
        "nll": float(2 * n),
        "reference_nll": float(n),
        "direct_kl_sum": 0.125 * n,
        "kl_sum": 0.25 * n,
    }


class TestLedger(unittest.TestCase):
    def test_validation(self):
        for name in check.PROFILES:
            good = row(name, 3, 8, 6)
            check.validate_row(good, name)
            for bad in (
                {"top1": 9},
                {"top1": True},
                {"nll": -0.125},
                {"kl_sum": math.inf},
                {"target_recovered": 2},
                {"bf16": "00"},
                {"top1_with_ties": 5},
                {"lanes": {} if good["lanes"] else {"lane_jobs": 40}},
            ):
                with self.subTest(tag=name, change=bad), self.assertRaises(ValueError):
                    check.validate_row(good | bad, name)
        z = row("packed3", 0, 8, 8)
        z["lanes"]["lane35_batch_down"] -= 1
        with self.assertRaises(ValueError):
            check.validate_row(z, "packed3")
        with self.assertRaises(ValueError):
            check.validate_row(row("packed2", 0, 8, 7), "packed3")

    def test_paired(self):
        data = {k: [row(k, 1, 3, 0), row(k, 2, 9, 9)] for k in check.PROFILES}
        data["packed2"][0].update(bf16="b" * 64, top1=3)
        with (
            patch.object(check, "reference", return_value={}),
            patch.object(check, "SAMPLES", 256),
        ):
            r = check.report(data)
        self.assertEqual(r["models"]["packed2"]["different_from_local_bf16"], [1])
        self.assertEqual(r["models"]["reference"]["agreement"], 0.75)
        self.assertAlmostEqual(r["models"]["reference"]["ppl_ratio"], math.e)
        for item in r["contrasts"]:
            self.assertEqual(item["delta"]["kl"]["interval"], [0.0, 0.0])
            if item["candidate"] == "packed2":
                self.assertEqual(
                    item["delta"]["agreement"], {"mean": 0.25, "interval": [0.0, 1.0]}
                )
            elif item["base"] == "packed2":
                self.assertEqual(
                    item["delta"]["agreement"], {"mean": -0.25, "interval": [-1.0, 0.0]}
                )
            else:
                self.assertEqual(item["delta"]["agreement"]["interval"], [0.0, 0.0])

    def test_reference(self):
        with self.assertRaises(ValueError):
            check.reference([])


if __name__ == "__main__":
    unittest.main()
