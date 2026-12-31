"""Check the paired digit experiment independently of device access."""

import copy
import unittest

import quint_digits_check as ck


class DigitStudy(unittest.TestCase):
    def setUp(self):
        self.prior = {
            "input": "1" * 64,
            "projections": [{"bf16": "2" * 64}, {"bf16": "3" * 64}],
        }
        self.example = self.prior | {"order": ck.schedule(11), "windows": {}}
        for w, order in self.example["order"]:
            values = {"dual": 4, "q48": 6, "q48_digits": 2, "q48_mul": 9}
            self.example["windows"][str(w)] = {
                "rows": ck.reuse.rows(w),
                "output": dict.fromkeys(ck.NAMES, "3" * 64),
                "calls": {k: [128, 128] for k in ck.NAMES},
                "elapsed_ms": [[values[k] for k in order] for _ in range(9)],
            }

    def test_schedule(self):
        self.assertEqual(
            ck.PROFILE.warps, {"dual": [8, 8]} | {key: [4, 8] for key in ck.NAMES[1:]}
        )
        for w in ck.WINDOWS:
            trials = [dict(ck.schedule(i))[w] for i in range(40)]
            for k in ck.NAMES:
                self.assertEqual(
                    [sum(t[j] == k for t in trials) for j in range(8)], [10] * 8
                )
            for t in trials:
                self.assertEqual(t, t[::-1])
        measured = ck.measured(self.example, 11, self.prior)
        totals = ck.summary([measured])
        self.assertEqual(totals["bf16_values_per_mode_window"], 2**21)
        for q in totals["windows"].values():
            self.assertEqual(q["fastest"], "q48_digits")
            vs = q["differences"]
            self.assertEqual(vs["q48_digits_over_q48"], {"speed": 3, "wins": 1})
            self.assertEqual(vs["q48_mul_over_q48"]["wins"], 0)
            self.assertAlmostEqual(vs["q48_mul_over_q48"]["speed"], 2 / 3)
            self.assertAlmostEqual(vs["q48_mul_over_q48_digits"]["speed"], 2 / 9)
            self.assertAlmostEqual(vs["q48_over_dual"]["speed"], 2 / 3)

    def test_mixed(self):
        for name, value in (
            ("rows", ck.reuse.rows(16)),
            ("output", dict.fromkeys(ck.NAMES, "2" * 64)),
            ("calls", {"dual": [128, 128]}),
            ("elapsed_ms", [[1] * 10] * 9),
        ):
            trace = copy.deepcopy(self.example)
            trace["windows"]["256"][name] = value
            with self.assertRaises(ValueError):
                ck.measured(trace, 11, self.prior)
        with self.assertRaises(ValueError):
            ck.measured(self.example, 12, self.prior)

    def test_changed_build(self):
        raw = {
            "ptx": ck.reuse.kernel.PROFILE.ptx,
            "source": dict.fromkeys(ck.CHANGED, "1" * 64),
        }
        for key, wrong in (
            ("ptx", raw["ptx"]),
            ("warps", ck.reuse.kernel.PROFILE.warps),
            ("source", raw["source"]),
        ):
            d = {
                "ptx": ck.PROFILE.ptx,
                "warps": ck.PROFILE.warps,
                "source": dict.fromkeys(ck.CHANGED, "2" * 64),
            }
            d[key] = wrong
            with self.assertRaises(ValueError):
                ck.audit(d, raw, {}, False)


if __name__ == "__main__":
    unittest.main()
