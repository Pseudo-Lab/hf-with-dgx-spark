"""Reject stale time windows, copied grids and mismatched attention outputs."""

import copy
import unittest

import mixed_panel_check as c
import paired_panel_check as panels


class Checks(unittest.TestCase):
    def test_windows(self):
        rows = [
            {
                "layout": name,
                "ns": ns,
                "events": [{"first_ns": 10, "last_ns": ns - 10} for _ in range(32)],
            }
            for name, ns in zip(c.TRIALS, [120, 70, 70, 120], strict=True)
        ]
        t = c.summary(rows)
        self.assertEqual(t["decode_speedup"], 2)
        self.assertAlmostEqual(t["speedup"], 120 / 70)
        bad = copy.deepcopy(rows)
        bad[1]["events"][7]["first_ns"] += 1
        with self.assertRaises(ValueError):
            c.summary(bad)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            c.summary(rows)

    def test_equal_grid(self):
        digest = "7" * 64
        timing = {
            name: {
                "grid": c.grid(name),
                "expected": digest,
                "linear": digest,
                "checks": {"A": digest, "B": digest},
                "count": n,
                "elements": n * 32 * panels.ROWS[name],
                "ns": [2 if tag == "A" else 1 for tag in panels.ORDER],
                "order": panels.ORDER,
            }
            for name, n in panels.COUNTS.items()
        }
        control = {"timing": copy.deepcopy(timing)}
        self.assertEqual(c.controls(timing, control)["output"]["speedup"], 2)
        self.assertEqual(
            timing["output"]["grid"][0], ["panel_i8_paired_4096_32", 512, 32]
        )
        self.assertEqual(
            timing["qkvz"]["grid"][-1], ["panel_i8_mixed_2048_32", 1536, 64]
        )
        self.assertEqual(
            timing["query"]["grid"][-1], ["panel_i8_mixed_2048_32", 1024, 64]
        )
        for k in panels.COUNTS:
            bad = copy.deepcopy(timing)
            bad[k]["grid"][0][1] //= 2
            with self.assertRaises(ValueError):
                c.controls(bad, control)
            bad = copy.deepcopy(timing)
            bad[k]["checks"]["B"] = "0" * 64
            with self.assertRaises(ValueError):
                c.controls(bad, control)

    def test_width(self):
        self.assertEqual(
            panels.launches(True, mixed=True)[:2],
            [
                ["panel_i8_mixed_2048_32", 1536, 1, 64],
                ["panel_i8_mixed_4096_32", 512, 1, 32],
            ],
        )
        self.assertEqual(len(panels.launches(True, mixed=True)), 80)
        self.assertEqual(
            panels.names(["z_panel_i8_2048_32"], True, mixed=True),
            ["z_panel_i8_mixed_2048_32"],
        )
        with self.assertRaises(ValueError):
            panels.names([], False, mixed=True)
        with self.assertRaises(ValueError):
            panels.launches(False, mixed=True)


if __name__ == "__main__":
    unittest.main()
