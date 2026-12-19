"""Exercise paired timings and rejection of changed draft steps without CUDA."""

import copy
import unittest

import narrow_experts_check as check


class TestNarrow(unittest.TestCase):
    def setUp(self):
        mtp = check.ev.read(check.base.ROOT / "mtp.json")
        self.gold, self.history = check.controls(mtp)
        prior = {r["case"]: r for r in mtp["runs"] if r["mode"] == check.REPLAY}
        self.rows = [
            copy.deepcopy(prior[key]) | {"mode": name} for name, key in check.schedule()
        ]

    def stats(self):
        return check.aggregate(self.rows, self.gold, self.history)

    def test_no_change(self):
        stats = self.stats()
        self.assertEqual(len(self.rows), 24)
        for mode in check.MODES:
            self.assertEqual(stats["timing"][mode]["pooled"]["tokens"], 2065)
        for key in (*check.CASES, "pooled"):
            self.assertEqual(stats["contrasts"]["original"][key]["pairs"], [1.0] * 4)

    def test_timed_change(self):
        for r in self.rows:
            if r["mode"] == "narrow":
                for key in ("first_ns", "last_ns", "total_ns"):
                    r[key] *= 2
        stats = self.stats()
        for name in check.MODES[:-1]:
            effect = stats["contrasts"][name]["pooled"]
            self.assertAlmostEqual(effect["wall"], 0.5)
            self.assertAlmostEqual(effect["decode"], 0.5)

    def test_reject(self):
        for key, value in {
            "output": "a" * 64,
            "cache": "f" * 64,
            "mixer": {"extra": 1},
            "case": "struct",
            "history": "a" * 64,
            "periodic": True,
            "widths": {},
            "total_ns": 1,
        }.items():
            with self.subTest(key):
                original = self.rows[5]
                self.rows[5] = original | {key: value}
                with self.assertRaises(ValueError):
                    self.stats()
                self.rows[5] = original

    def test_order(self):
        self.rows.reverse()
        with self.assertRaises(ValueError):
            self.stats()

    def test_widths(self):
        for bad in (True, 1, 9):
            with self.assertRaises(ValueError):
                check.capture("narrow", bad)
        for k in check.CASES:
            self.assertEqual(
                set(map(int, self.history[k]["widths"])), set(check.WIDTHS)
            )
            self.assertEqual(self.history[k]["periodic"], 0)
            self.assertEqual(
                self.history[k]["proof"], check.ev.fingerprint(self.gold[k])
            )
        self.assertEqual(sum(check.capture("original", 3).values()), 80)


if __name__ == "__main__":
    unittest.main()
