"""Adversarial checks for matching expert visits, timings and dense outputs."""

import copy
import unittest

import quint_reuse_check as ck


class Reuse(unittest.TestCase):
    def setUp(self):
        self.ref = {
            "input": "1" * 64,
            "projections": [{"bf16": "2" * 64}, {"bf16": "3" * 64}],
        }
        self.trace = self.ref | {"order": ck.schedule(7), "windows": {}}
        for w, order in self.trace["order"]:
            # Use distinct mirrored values to catch either wrong index.
            durations = [(ck.NAMES.index(k) + 1) * ck.CALLS / 1000 for k in order]
            self.trace["windows"][str(w)] = {
                "rows": ck.rows(w),
                "calls": {k: [ck.CALLS] * 2 for k in ck.NAMES},
                "output": dict.fromkeys(ck.NAMES, "3" * 64),
                "elapsed_ms": [
                    [t * (1 if j < 5 else 3) for j, t in enumerate(durations)]
                    for _ in range(ck.TRIALS)
                ],
            }

    def test_all_visits(self):
        self.assertEqual(ck.CALLS, 128)
        for w in ck.WINDOWS:
            ids = ck.rows(w)
            self.assertEqual(len(ids), 128)
            self.assertEqual(sorted(ids), sorted(list(range(32)) * 4))
            for j in range(32):
                live = [i for i, k in enumerate(ids) if k == j]
                self.assertEqual(
                    live, list(range(live[0], live[0] + 4 * (w // 8), w // 8))
                )
        for w in [0, -1, 4, 8.0, 48, True]:
            with self.assertRaises(ValueError):
                ck.rows(w)

    def test_rotation(self):
        self.assertEqual([ck.schedule(i)[0][0] for i in range(4)], [8, 16, 32, 256])
        for w in ck.WINDOWS:
            starts = [dict(ck.schedule(i))[w][0] for i in range(40)]
            self.assertEqual([starts.count(k) for k in ck.NAMES], [8] * 5)
        measured = ck.measured(self.trace, 7, self.ref)
        for row in measured.values():
            self.assertEqual(set(row), set(ck.NAMES))
            for j, k in enumerate(ck.NAMES):
                self.assertAlmostEqual(row[k], 2 * (j + 1))
        s = ck.summary([measured], {"dual": 1, "q44": 4, "q48": 2, "q84": 3, "q88": 2})
        self.assertEqual(s["fixed_quint"], "q48")
        self.assertEqual(s["windows"]["8"]["fastest"], "dual")
        self.assertAlmostEqual(s["windows"]["8"]["fixed_vs_best_cost"], 1.5)

    def test_failures(self):
        for key, bad in [
            ("rows", ck.rows(8)),
            ("calls", {}),
            ("output", dict.fromkeys(ck.NAMES, "2" * 64)),
            ("elapsed_ms", [[1] * 9] * 9),
            ("elapsed_ms", [[1] * 9 + [float("nan")]] * 9),
        ]:
            d = copy.deepcopy(self.trace)
            d["windows"]["32"][key] = bad
            with self.assertRaises(ValueError):
                ck.measured(d, 7, self.ref)
        with self.assertRaises(ValueError):
            ck.measured(self.trace, 6, self.ref)


if __name__ == "__main__":
    unittest.main()
