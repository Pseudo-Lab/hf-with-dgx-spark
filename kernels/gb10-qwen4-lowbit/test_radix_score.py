"""Exact three-bit budgets, feasible alternatives and independent tag layout."""

import unittest

import radix_score_check as check


class Score(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(check.BUDGET, 20986738890)
        for k in check.CHOICES:
            self.assertEqual(
                check.model_bytes([k] * 80), check.fit.payload([k] * 40)["bytes"]
            )
        self.assertEqual(check.BUDGET - check.model_bytes([84] * 80), 248146)
        self.assertGreater(check.model_bytes([90] * 80), check.BUDGET)
        with self.assertRaises(ValueError):
            check.model_bytes([84] * 79)
        with self.assertRaises(ValueError):
            check.model_bytes([84] * 79 + [85])

    def test_split(self):
        # Up saves two units per decrement, down saves one.
        # Two 84 -> 90 upgrades (2+2) fit with one 84 -> 76 downgrade
        # (-3) only when the last 209,716 bytes remain available.
        target = [84] * 80
        target[1], target[3], target[5] = 90, 90, 76
        self.assertLessEqual(check.model_bytes(target), check.BUDGET)
        self.assertGreater(check.model_bytes([*target[:-1], 90]), check.BUDGET)
        data = [{k: float(k != t) for k in check.CHOICES} for t in target]
        self.assertEqual(check.allocate(data, paired=False), target)
        paired = check.allocate(data, paired=True)
        self.assertEqual(paired[::2], paired[1::2])
        self.assertNotEqual(paired, target)
        self.assertLessEqual(check.model_bytes(paired), check.BUDGET)

    def test_best(self):
        # All 84s form a uniquely optimal layout, despite padding.
        data = [{k: float(k != 84) for k in check.CHOICES}] * 80
        for paired in (True, False):
            self.assertEqual(check.allocate(data, paired=paired), [84] * 80)
        self.assertEqual(
            check.allocate([dict.fromkeys(check.CHOICES, 1.0)] * 80, paired=False),
            [64] * 80,
        )


if __name__ == "__main__":
    unittest.main()
