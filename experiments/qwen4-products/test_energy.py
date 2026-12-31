"""Offline tests for GPU energy windows, trial pairing and identity checks."""

import copy
import unittest
from unittest.mock import patch

import energy_meter as meter
import energy_plan as plan


class Tests(unittest.TestCase):
    def span(self):
        return {
            "pre": [[1, 2, 10], [3, 4, 10], [5, 6, 12]],
            "begin_ns": 7,
            "end_ns": 10**9 + 7,
            "post": [[10**9 + 8, 10**9 + 9, 2812], [10**9 + 10, 10**9 + 11, 2818]],
        }

    def test_energy_fringe_does_not_enter_primary_measure(self):
        data = self.span()
        d = meter.bounds(data)
        self.assertEqual(d["mj"], 2800)
        self.assertEqual(d["next_mj"], 2806)
        self.assertEqual(d["outer_ns"], 10**9)
        self.assertEqual(d["bracket_ns"], 10**9 + 3)

    def test_disallow_overlap_resets_and_missing_ticks(self):
        for key, i, j, x in (
            ("pre", 2, 1, 9),
            ("pre", -1, 2, 10),
            ("pre", -1, 2, 9),
            ("post", 0, 0, 4),
            ("post", 1, 2, 2800),
            ("post", 0, 2, 11),
            ("pre", 0, 0, True),
            ("post", 1, 2, 2818.0),
            ("pre", 1, 2, 11),
        ):
            item = self.span()
            item[key][i][j] = x
            with self.subTest(change=(key, i, j, x)), self.assertRaises(ValueError):
                meter.bounds(item)
        for k in ("pre", "post"):
            item = self.span()
            item[k] = item[k][:1]
            with self.assertRaises(ValueError):
                meter.bounds(item)

    def test_timer_is_not_queried_inside_generation(self):
        events = []
        clock = meter.Meter.__new__(meter.Meter)
        sample = self.span()

        def boundary():
            events.append("meter")
            return sample["pre" if len(events) == 1 else "post"]

        def call():
            events.extend(["begin", "end"])
            return 42

        with (
            patch.object(clock, "tick", side_effect=boundary),
            patch.object(clock, "now", side_effect=[7, 10**9 + 7]),
        ):
            value, window = clock.call(call)
        self.assertEqual(value, 42)
        self.assertEqual(events, ["meter", "begin", "end", "meter"])
        self.assertEqual(window, sample)

    def test_orders(self):
        seen = 0
        for p in plan.PROCESSES:
            seq = plan.order(p)
            self.assertEqual(seq, list(reversed(seq)))
            self.assertEqual(len(seq), 18 if p.startswith("edit-") else 6)
            seen += len(seq)
            for case, policy in set(seq):
                self.assertEqual(seq.count((case, policy)), 2)
        self.assertEqual(seen, 90)
        self.assertEqual(
            sorted(r for c, r in plan.order("edit-w3")[:9:3]), sorted(plan.RULES)
        )
        with self.assertRaises(ValueError):
            plan.order("unknown")

    def test_workload_changes_are_visible(self):
        original = {
            "input_ids": [1, 2],
            "output_ids": [53, 81],
            "cache": {"a": "sha"},
            "response": "digest",
        }
        same = copy.deepcopy(original)
        self.assertEqual(plan.difference(original, same), [])
        for k in original:
            bad = copy.deepcopy(original)
            bad[k] = None
            self.assertEqual(plan.difference(original, bad), [k])


if __name__ == "__main__":
    unittest.main()
