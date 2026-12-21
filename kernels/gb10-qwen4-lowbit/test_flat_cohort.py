"""Reject missing DeltaNet clocks, asymmetric order or altered request geometry."""

import unittest
from collections import Counter

import flat_cohort_check as c


class Timing(unittest.TestCase):
    def test_geometry(self):
        for width in (4, 8):
            m = "flat" + str(width)
            self.assertEqual(c.plan("ring-mid", m), (width, "flat"))
            self.assertEqual(c.plan("lossless-plus", m), (width, "bf16-flat"))
            self.assertEqual(c.jobs(m)["prompt_flat"], 30 * 8 // width)
            self.assertNotIn("prompt_rows", c.jobs(m))
        with self.assertRaises(ValueError):
            c.plan("lossless-plus", "flat16")

    def test_clock(self):
        pairs = c.order()
        self.assertEqual(len(pairs), 64)
        leaders = Counter(pairs[::2])
        self.assertEqual(set(leaders.values()), {4})
        self.assertEqual(len(leaders), 8)
        for phase in c.PHASES:
            rows = []
            for mode, idx in pairs:
                x = 1 if mode.startswith("flat") else 2
                stats = (
                    {"ms": [x] * (30 * 8 // int(mode[-1]))}
                    if phase == "delta"
                    else {"ns": x * 10**6}
                )
                rows.append({"mode": mode, "order": idx, **stats})
            result = c.times(rows, phase)
            for width in ("4", "8"):
                self.assertEqual(result[width]["pooled_speed"], 2.0)
                self.assertEqual(result[width]["wins"], 16)
            with self.assertRaises(ValueError):
                c.times(rows[:-1], phase)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                c.times(rows, phase)
            rows[0], rows[1] = rows[1], rows[0]
            if phase == "delta":
                rows[0]["ms"].pop()
            else:
                rows[0]["ns"] = False
            with self.assertRaises(ValueError):
                c.times(rows, phase)


if __name__ == "__main__":
    unittest.main()
