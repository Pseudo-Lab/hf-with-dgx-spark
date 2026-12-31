"""Reject missing projector captures and requests that silently skip a pass."""

import unittest

import linked_ple_check as q


class TestPanel(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(q.ORDER, (False, True, True, False))
        for mode, keys in q.CASES.items():
            first = list(keys)
            for i, on in enumerate(q.ORDER):
                order = first[::-1] if i % 2 else first
                self.assertEqual(q.sequence(mode, i), order + order[::-1] + order)
                self.assertEqual(q.options(mode, i)["linked_ple"], on)
                self.assertEqual(q.options(mode, i)["draft"]["cycle_width"], 512)
                self.assertEqual(q.options(mode, i)["ahead_grams"], mode == "bf16")

    def test_capture(self):
        widths = [32, 32, 64, 64, 128, 256, 512]
        d = {
            "preflight": [
                {
                    "width": w,
                    "commits": w,
                    "reference_steps": 512 if not i else 0,
                    "forwards": 3,
                    "snapshot_bytes": w * q.ev.V * 2,
                }
                for i, w in enumerate(widths)
            ],
            "bytes": 41943040,
            "panel_calls": 7,
            "ahead_calls": 9,
        }
        q.validate_capture(d, "bf16", 1)
        q.validate_capture(d | {"ahead_calls": 0}, "w3", 2)
        q.validate_capture(d | {"bytes": 0, "panel_calls": 0}, "bf16", 3)
        for bad in (
            {"bytes": 0},
            {"panel_calls": 6},
            {"panel_calls": 8},
            {"preflight": d["preflight"][:-1]},
            {"ahead_calls": 0},
        ):
            with self.subTest(**bad), self.assertRaises(ValueError):
                q.validate_capture(d | bad, "bf16", 1)
        for mode, index in (("w3", 2), ("bf16", 0), ("bf16", 3)):
            with self.assertRaises(ValueError):
                q.validate_capture(d, mode, index)


if __name__ == "__main__":
    unittest.main()
