"""Require every request, panel, state commit and timing interval at C128."""

import unittest

import queue128_check as q


class LargeQueue(unittest.TestCase):
    def test_capture(self):
        p = {"panels": "both", "state": "p4w16"}
        v = {
            "calls": q.calls(p),
            "expert_grid": q.expert_grid(p),
            "delta_grid": {"batch_delta16": 480},
            "extra_bytes": 383385604,
            "state": "p4w16",
            "setup_ns": 1,
        }
        self.assertEqual(v["calls"].count("compact_tiles"), 40)
        self.assertEqual(v["calls"].count("z_panel_i8_paired_2048_32"), 120)
        self.assertEqual(v["calls"].count("mixer_i8_down128"), 81)
        self.assertEqual(
            v["expert_grid"],
            [
                ["w3_planar_tiles_up", 8, 280, 256],
                ["w3_planar_tiles_down", 16, 280, 256],
            ]
            * 40,
        )
        q.arm(v, p)
        for k, bad in [
            ("extra_bytes", 0),
            ("setup_ns", True),
            ("delta_grid", {"batch_delta16": 120}),
            ("expert_grid", []),
            ("calls", v["calls"][1:]),
        ]:
            with self.assertRaises(ValueError):
                q.arm(v | {k: bad}, p)

    def test_coverage(self):
        rows = [{"tokens": 512, "output": str(i)} for i in range(128)]
        proof = {
            "results": rows,
            "schedule": [[j, 0, 511] for j in range(128)],
            "heads": 16,
            "plans": 640,
            "stored_logits": 0,
        }
        q.proof(proof, rows)
        for k, bad in [
            ("stored_logits", 1),
            ("results", rows[:64]),
            ("schedule", []),
            ("plans", 0),
        ]:
            with self.assertRaises(ValueError):
                q.proof(proof | {k: bad}, rows)
        run = {
            "steps": 511,
            "ns": 10**11,
            "events": [
                dict(
                    row,
                    slot=i,
                    first_step=0,
                    last_step=511,
                    start_ns=0,
                    first_ns=10**10,
                    last_ns=10**11,
                )
                for i, row in enumerate(rows)
            ],
        }
        trials = [{"layout": k, "waves": [run]} for k in q.ab.ORDER]
        v = q.timings(trials, rows)
        self.assertAlmostEqual(v["base"]["tps"], 65536 / 100)
        self.assertAlmostEqual(v["routes"]["decode_tps"], 65408 / 90)
        run["events"][-1]["output"] = "missing"
        with self.assertRaises(ValueError):
            q.timings(trials, rows)


if __name__ == "__main__":
    unittest.main()
