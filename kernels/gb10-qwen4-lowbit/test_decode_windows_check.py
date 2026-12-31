"""Reject partial and mislabeled decode windows without a GPU."""

import unittest

import decode_windows_check as c


def windows(vector):
    result = []
    for start in c.STARTS:
        data = {k: [n * c.COUNT, c.COUNT * 100] for k, n in c.required(vector).items()}
        data["other_kernel"] = [20, 100 * c.COUNT]
        result.append(
            {
                "start": start,
                "count": c.COUNT,
                "by_name": data,
                "calls": sum(n for n, _ in data.values()),
                "kernel_ns": sum(t for _, t in data.values()),
            }
        )
    return result


class Accounting(unittest.TestCase):
    def test_period(self):
        rows = windows(False)
        data = c.summary(rows, False)
        self.assertAlmostEqual(data["kernel_ms_per_step"], 0.0008)
        self.assertAlmostEqual(sum(v[-1] for v in data["kernels"]), 100)
        with self.assertRaises(ValueError):
            c.summary(rows[:-1], False)
        with self.assertRaisesRegex(ValueError, "period"):
            c.summary(rows[::-1], False)

    def test_scalar(self):
        with self.assertRaisesRegex(ValueError, "Wrong projection"):
            c.summary(windows(True), False)

    def test_partial(self):
        rows = windows(True)
        t = rows[1]
        t["by_name"]["vocab4_d32"][0] -= 1
        t["calls"] -= 1
        with self.assertRaisesRegex(ValueError, "Incomplete trace"):
            c.summary(rows, True)

    def test_totals(self):
        rows = windows(True)
        rows[0]["kernel_ns"] += 1
        with self.assertRaisesRegex(ValueError, "Bad device totals"):
            c.summary(rows, True)


if __name__ == "__main__":
    unittest.main()
