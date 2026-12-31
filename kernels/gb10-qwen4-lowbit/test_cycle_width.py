"""Recompute routing and catch mislabeled 256-row trials without CUDA."""

import unittest
from collections import Counter

import cycle_width_check as c


class Checks(unittest.TestCase):
    def test_bounds(self):
        trace = {
            "history": [[255, 255, 255, 254], [255, 255, 20, 254]],
            "cycles": [0, 1],
            "paired": [0],
            "groups": [[0, 2304, 16], [1, 2560, 8]],
        }
        got = c.dispatch(trace, 278, 2304, 256)
        self.assertEqual(got["widths"], {"256": [2, 277]})
        self.assertEqual(got["long"], 2)
        with self.assertRaises(ValueError):
            c.dispatch(trace, 278, 2304, 128)
        for change in [
            {"history": [[255, 255, 256, 254], [255, 255, 19, 254]]},
            {"history": [[255, 255, 255, 254], [255, 255, 20, 253]]},
            {"cycles": [1]},
            {"cycles": [0, 1, 1]},
            {"cycles": [True, 0]},
            {"groups": [[0, 2304, 16], [1, 2560, 16]]},
            {"paired": [0, 1]},
        ]:
            with self.subTest(**change), self.assertRaises(ValueError):
                c.dispatch(trace | change, 278, 2304, 256)

    def test_boundaries(self):
        for end, group in [
            (2560, 16),
            (2561, 8),
            (5632, 8),
            (5633, 4),
            (9216, 4),
            (9217, 2),
        ]:
            src = {
                "history": [[255, 255, 127, 254]],
                "cycles": [0],
                "paired": [0] if group == 16 else [],
                "groups": [[0, end - 256, group]],
            }
            c.dispatch(src, 130, end - 256, 256)

    def test_preflight(self):
        records = [
            {"width": n, "commits": n, "forwards": 3, "snapshot_bytes": n * c.ev.V * 2}
            for n in (32, 32, 64, 64, 128, 128, 128, 128, 256, 256, 256, 256)
        ]
        c.preflight(records)
        for overrides in (
            {"width": 128},
            {"commits": 255},
            {"forwards": 1},
            {"snapshot_bytes": 0},
        ):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                c.preflight(records[:-1] + [records[-1] | overrides])

    def test_fixed(self):
        trace = {
            "history": [[511, 511, 511, 510], [255, 255, 20, 254]],
            "cycles": [0, 1],
            "paired": [],
            "groups": [[0, 98, 8], [1, 610, 8]],
        }
        got = c.dispatch(trace, 534, 98, 512, fixed=True)
        self.assertEqual(got["widths"], {"512": [1, 512], "256": [1, 21]})
        self.assertEqual(got["long"], 1)
        for bad in (
            {"paired": [0]},
            {"groups": [[0, 98, 8], [1, 610, 4]]},
            {"cycles": [0]},
        ):
            with self.assertRaises(ValueError):
                c.dispatch(trace | bad, 534, 98, 512, fixed=True)
        with self.assertRaises(ValueError):
            c.dispatch(trace, 534, 98, 512)
        with self.assertRaises(ValueError):
            c.dispatch(trace, 534, 98, 256, fixed=True)
        records = [
            {
                "width": n,
                "commits": n,
                "forwards": 3,
                "snapshot_bytes": n * c.ev.V * 2,
                "reference_steps": 512 if not i else 0,
            }
            for i, n in enumerate((32, 32, 64, 64, 128, 256, 512))
        ]
        c.preflight(records, fixed=True)
        with self.assertRaises(ValueError):
            c.preflight(records)
        records[-1]["reference_steps"] = 512
        with self.assertRaises(ValueError):
            c.preflight(records, fixed=True)
        for mode in c.KEYS:
            self.assertEqual(c.config(mode, fixed=True)["draft"]["cycle_width"], 512)
            self.assertEqual(
                [w for w, k in c.sequence(mode, fixed=True) if k == "struct"],
                [256, 512, 512, 256, 512, 256, 256, 512],
            )

    def test_order(self):
        for mode, keys in c.KEYS.items():
            rows = c.sequence(mode)
            for k in keys:
                self.assertEqual(tuple(w for w, key in rows if key == k), c.ORDER)
            self.assertEqual(
                Counter(rows), Counter({(w, k): 4 for w in (128, 256) for k in keys})
            )
            self.assertFalse(c.config(mode)["settings"]["screen_head"])


if __name__ == "__main__":
    unittest.main()
