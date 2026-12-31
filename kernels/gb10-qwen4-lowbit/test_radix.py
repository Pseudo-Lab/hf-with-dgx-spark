"""Check bit budgets, positional mirrors and active tag bounds."""

import unittest

import budgets
import radix_check as check


class Codes(unittest.TestCase):
    def test_layout(self):
        for n in check.ACTIVE:
            group, b = check.width(n)
            self.assertLessEqual(n**group, 1 << b)
            self.assertGreater((n + 1) ** group, 1 << b)
        for plan in ([76] * 16 + [90] * 24, [64] * 24 + [128] * 16, [84] * 40):
            self.assertLessEqual(
                8 * check.payload(plan)["bytes"], 3 * budgets.PARAMETERS
            )
        for plan in ([76] * 15 + [90] * 25, [64] * 23 + [128] * 17):
            self.assertGreater(8 * check.payload(plan)["bytes"], 3 * budgets.PARAMETERS)

    def test_tied_rows(self):
        base = [
            [(i // 2 + 5) * 4 + j + (i % 2) * 32768 for j in range(4)]
            for i in range(128)
        ]
        for k in check.SEEDS:
            for n in check.ACTIVE:
                sub = check.initialize(base, n, k)
                self.assertEqual(len(sub), n)
                self.assertEqual(len(set(map(tuple, sub))), n)
                for j, row in enumerate(sub):
                    self.assertEqual(base.index(row) % 16, j % 16)
                levels = sub + [sub[i % 16] for i in range(n, 128)]
                check.verify_active(levels, n)
                levels[-2:] = sub[:2]
                with self.assertRaises(ValueError):
                    check.verify_active(levels, n)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            check.payload([90] * 39)
        with self.assertRaises(ValueError):
            check.select({})
        with self.assertRaises(ValueError):
            check.width(91)


if __name__ == "__main__":
    unittest.main()
