"""Check matched choice layout, strict counters and two elapsed clock reads."""

import collections
import unittest

import pick_plan as p


class TestPick(unittest.TestCase):
    def test_mirror(self):
        order = p.order()
        self.assertEqual(len(order), 72)
        self.assertEqual(order, order[::-1])
        self.assertEqual(collections.Counter(order), {k: 2 for k in p.order(True)})
        for stage in p.plan.CATEGORIES:
            first = [m for i, m in order[:36:3] if p.plan.pairs()[i][1] == stage]
            self.assertCountEqual(first, list(p.MODES))

    def test_no_silent_fallback(self):
        for name in p.MODES:
            trace = [1, 2, 3]
            p.check_count(name, trace, 0 if name == "float32" else 3)
            for invalid in (1, 2, True, 4):
                with self.assertRaises(ValueError):
                    p.check_count(name, trace, invalid)
        with self.assertRaises(ValueError):
            p.check_count("rust", [], 0)

    def test_both_clocks(self):
        t = {
            "first_ns": 1,
            "last_ns": 2,
            "total_ns": 8_000_000_000,
            "outer_ns": 8_000_010_000,
            "raw_ns": 8_000_010_600,
        }
        p.check_window(t)
        for k, bad in (
            ("first_ns", False),
            ("raw_ns", 8_200_000_000),
            ("outer_ns", 7_999_999_999),
            ("last_ns", 8_000_000_001),
        ):
            with self.assertRaises(ValueError):
                p.check_window({**t, k: bad})

    def test_direct(self):
        class Missing:
            def __init__(self):
                self.entries = {}

        op = p.Direct(Missing())
        self.assertIsNone(op.lookup(object()))
        self.assertEqual(op.hits, 0)


if __name__ == "__main__":
    unittest.main()
