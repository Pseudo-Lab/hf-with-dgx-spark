"""Checks for arithmetic and sufficiency of restart evidence without a browser."""

import unittest

import reopen_check as reopen


class Restart(unittest.TestCase):
    def test_book(self):
        people = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
        for n in range(1, 19):
            for payer in "ABC":
                for group in people:
                    paid = dict.fromkeys("ABC", 0)
                    paid[payer] = n
                    for unit in range(n):
                        paid[group[unit % len(group)]] -= 1
                    self.assertEqual(
                        reopen.allocation([["거래", payer, n, group]]),
                        [n, *paid.values()],
                    )

    def test_ship(self):
        for now in range(7):
            for target in range(1, 13):
                for pack in range(1, 8):
                    units = 0
                    while units + now < target:
                        units += pack
                    self.assertEqual(
                        reopen.supply(["품목", now, target, 91, pack]),
                        [now, units, 91 * units],
                    )
        self.assertEqual(reopen.supply(reopen.STOCK[5]), [3, 12, 4200])
        self.assertEqual(reopen.data_after("stock", reopen.STOCK, "restart")[5][1], 15)

    def test_closed_and_edited(self):
        rows = reopen.STOCK
        views = {
            key: reopen.expected("stock", reopen.data_after("stock", rows, key))
            for key in reopen.PHASES
        }
        row = {
            "views": views,
            "chrome": "unit",
            "processes": 2,
            "stage": "close",
            "failure": None,
        }
        self.assertIsNone(reopen.assess("stock", rows, row))
        with self.assertRaisesRegex(ValueError, "restart"):
            reopen.assess("stock", rows, {**row, "processes": 1})
        with self.assertRaisesRegex(ValueError, "evidence"):
            reopen.assess(
                "stock", rows, {**row, "views": dict(list(views.items())[:-1])}
            )
        views["restart"]["rows"][5][0] = 6
        self.assertEqual(reopen.assess("stock", rows, row), "restart-values")

    def test_unobserved_steps(self):
        row = {
            "views": {},
            "chrome": "unit",
            "processes": 1,
            "stage": "initial",
            "failure": "control-timeout",
        }
        self.assertEqual(reopen.assess("trip", [], row), "initial-control-timeout")
        with self.assertRaises(ValueError):
            reopen.assess("trip", [], {**row, "failure": None})
        with self.assertRaises(ValueError):
            reopen.assess("trip", [], {**row, "views": {"restart": {}}})


if __name__ == "__main__":
    unittest.main()
