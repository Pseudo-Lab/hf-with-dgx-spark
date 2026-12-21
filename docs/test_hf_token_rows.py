"""Check the exact launch names, nested events, and paired full-prompt timings."""

import unittest

import check_hf_token_rows as t


class TestRows(unittest.TestCase):
    def test_order(self):
        self.assertEqual(t.widths(3), t.widths(4)[::-1])
        self.assertEqual(t.widths(0), t.widths(7)[::-1])
        for i in (1, 2, 5, 6, False):
            with self.assertRaises(ValueError):
                t.widths(i)

    def test_names(self):
        for i in (0, 3):
            d = t.ev.read(t.pf.OUT / t.pf.filename(i))
            control = d["events"]["32768-table"]
            arm = d["arm"]
            self.assertEqual(t.jobs(control, 32768, arm, width=64), control)
            label = "w3" if i == 0 else "exp"
            for w in (96, 128):
                events = control.copy()
                for side in ("up", "down"):
                    events[f"{label}_rows{w}_{side}"] = events.pop(
                        f"{label}_fused_long_{side}"
                    )
                self.assertEqual(t.jobs(events, 32768, arm, width=w), control)
                for broken, width in [
                    (events, 64),
                    (control, w),
                    (events, True),
                    (events | control, w),
                    (events | {f"{label}_rows{w}_up": 39}, w),
                    (events | {"job_transfer": 1}, w),
                    (events | {f"{label}_rows48_up": 40}, w),
                ]:
                    with self.assertRaises(ValueError):
                        t.jobs(broken, 32768, arm, width=width)

    def test_cost(self):
        samples = {"whole": [5.0] * 40, "up": [2.5] * 40, "down": [1.0] * 40}
        self.assertEqual(
            t.expert_samples(samples),
            {"whole": 200000000, "up": 100000000, "down": 40000000},
        )
        for xs in (
            [0.0] * 40,
            [1.0] * 39,
            [float("nan")] * 40,
            [float("inf")] * 40,
            [3.0] * 40,
            [True] * 40,
        ):
            with self.assertRaises(ValueError):
                t.expert_samples(samples | {"down": xs})

    def test_metrics(self):
        def make(j):
            return {
                "clocks": {
                    w: {
                        b: {k: (65 + j) * 10**6 * m for k in t.cold.INPUTS}
                        for b in ("up", "device")
                    }
                    for w, m in zip(t.WIDTHS, (2, 1, 4), strict=True)
                }
            }

        group = [make(0), make(1)]
        for n in t.cold.DEPTHS:
            stats = t.timing(group, n, "device")
            self.assertEqual(stats["96"]["wins"], 6)
            self.assertEqual(stats["128"]["wins"], 0)
            self.assertEqual(stats["96"]["ratio"], 2)
            self.assertEqual(stats["128"]["ratio"], 0.5)
            self.assertEqual(stats["96"]["process_ms"], [65, 66])
            self.assertAlmostEqual(
                stats["96"]["median_tps"], n * 500 * (1 / 65 + 1 / 66)
            )
            self.assertNotIn("median_tps", t.timing(group, n, "up")["64"])
            with self.assertRaises(ValueError):
                t.timing(group[:1], n, "up")


if __name__ == "__main__":
    unittest.main()
