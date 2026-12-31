"""Audit the narrow BF16 A/B schedule, using a recorded native transcript."""

import copy
import unittest

import narrow_dense_check as c


class Check(unittest.TestCase):
    def setUp(self):
        self.anchor = c.ev.read(c.dense.ROOT / "mtp.json")
        anchor = self.anchor
        events = {k: anchor["checked"][c.CONTROL][k] for k in c.CASES}
        self.d = {
            "proof": {k: anchor["proof"][k] for k in c.CASES},
            "checks": {
                m: {
                    "capture": {str(w): c.calls(m, w) for w in c.WIDTHS},
                    "events": copy.deepcopy(events),
                }
                for m in c.MODES
            },
            "runs": [],
        }
        for mode, k in c.timing_order():
            trial = next(
                r for r in anchor["runs"] if r["mode"] == c.CONTROL and r["case"] == k
            )
            self.d["runs"].append(trial | {"mode": mode})

    def test_shape(self):
        out = c.score(self.d, self.anchor)
        self.assertEqual(out["speedup"], {"all": 1.0, "conv": 1.0, "prose": 1.0})
        widths = [
            sum(pair)
            for pair in zip(*(v["widths"] for v in out["work"].values()), strict=True)
        ]
        self.assertEqual(widths, [388, 222, 112, 71, 43, 21, 33])
        self.assertEqual(c.ORDER, ("original", "narrow", "narrow", "original"))
        for w in c.WIDTHS:
            self.assertEqual(sum(c.calls("narrow", w).values()), 80)
        with self.assertRaises(ValueError):
            c.calls("narrow", 1)

    def test_results(self):
        for key in ("output", "cache", "widths", "history", "mode", "case", "first_ns"):
            bad = copy.deepcopy(self.d)
            bad["runs"][-1][key] = 0
            with self.assertRaises(ValueError):
                c.score(bad, self.anchor)
        self.d["runs"].pop()
        with self.assertRaises(ValueError):
            c.score(self.d, self.anchor)

    def test_capture(self):
        a = self.d["checks"]["narrow"]
        for w in c.WIDTHS:
            with self.subTest(w=w):
                data = a["capture"][str(w)]
                name = next(iter(data))
                data[name] += 1
                with self.assertRaisesRegex(ValueError, "capture"):
                    c.score(self.d, self.anchor)
                data[name] -= 1
        a["events"]["conv"]["proof"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "capture"):
            c.score(self.d, self.anchor)


if __name__ == "__main__":
    unittest.main()
