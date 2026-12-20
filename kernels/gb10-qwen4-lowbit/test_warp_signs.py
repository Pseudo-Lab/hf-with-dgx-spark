"""Validate the 2x2 sign-source and tag-order timing experiment."""

import copy
import unittest

import warp_signs_check as ck


class SignStudy(unittest.TestCase):
    def setUp(self):
        self.prior = {
            "input": "1" * 64,
            "projections": [{"bf16": "2" * 64}, {"bf16": "3" * 64}],
        }
        self.example = self.prior | {"order": ck.schedule(11), "windows": {}}
        for w, order in self.example["order"]:
            values = {"dual": 4, "q88": 6, "dual_reg": 2, "q88_reg": 9}
            self.example["windows"][str(w)] = {
                "rows": ck.reuse.rows(w),
                "output": dict.fromkeys(ck.NAMES, "3" * 64),
                "calls": {k: [128, 128] for k in ck.NAMES},
                "elapsed_ms": [[values[k] for k in order] for _ in range(9)],
            }

    def test_schedule(self):
        self.assertEqual(ck.PROFILE.warps, {k: [8, 8] for k in ck.NAMES})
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
            self.assertEqual(q["fastest"], "dual_reg")
            self.assertEqual(q["register_over_shared"]["dual"], {"speed": 2, "wins": 1})
            self.assertEqual(q["register_over_shared"]["q88"]["wins"], 0)
            self.assertAlmostEqual(q["register_over_shared"]["q88"]["speed"], 2 / 3)
            self.assertAlmostEqual(q["quint_over_dual"]["registers"], 2 / 9)
            self.assertAlmostEqual(q["quint_over_dual"]["shared"], 2 / 3)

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
