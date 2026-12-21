"""Reject a missing profiled pass or a silently changed launch width."""

import unittest

import profile_hf_long as p


class LayerProfile(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(p.order(0), (64, 128))
        self.assertEqual(p.order(3), (128, 64))
        for x in (True, 4, 7):
            with self.assertRaises(ValueError):
                p.order(x)

    def test_aggregate(self):
        for name, arm in (("w3", "w3"), ("exp", "staged")):
            for w, mode in ((64, "fused_long"), (128, "rows128")):
                names = {f"{name}_{mode}_{k}": [40, 100000] for k in ("up", "down")}
                detail = names | {
                    "delta_scan_heads": [30, 200000],
                    "attend_bands": [5, 70000],
                    "attend_pairs": [5, 30000],
                    "other_kernel": [500, 500000],
                }
                sample = {
                    "id": 101,
                    "cost": {"calls": 620, "kernel_ns": 1000000, "by_name": detail},
                }
                row = p.aggregate([sample, sample], arm, w, 101)
                self.assertEqual(row["sum_ms"], 1.0)
                self.assertEqual(row["expert_ms"], 0.2)
                self.assertAlmostEqual(row["attention_ms"], 0.1)
                self.assertEqual(row["scan_ms"], 0.2)
                self.assertEqual(row["top"][0], ["other_kernel", 0.5, 0.5])
                for args in (
                    ([sample], arm, w, 101),
                    ([sample] * 2, arm, 192 - w, 101),
                    ([sample] * 2, arm, w, 888),
                ):
                    with self.assertRaises(ValueError):
                        p.aggregate(*args)
                detail["delta_scan_heads"][0] = 29
                detail["other_kernel"][0] = 501
                with self.assertRaises(ValueError):
                    p.aggregate([sample] * 2, arm, w, 101)


if __name__ == "__main__":
    unittest.main()
