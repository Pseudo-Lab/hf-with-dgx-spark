"""Check event accounting without loading a device runtime."""

import unittest

import dflux_phase_check as p


class Phases(unittest.TestCase):
    def test_intervals(self):
        events = [[2, 1], [1, 0]]
        row = [7000, 5, 12000, 4, 3, 2, 8000, 3900, 100, 6300, 700]
        for k, n in (("A", 9), ("C", 11)):
            d = p.phases([row[:n], row[:n]], events, k, 5)
            self.assertEqual(d["total_ns"]["span"], 2 * sum(row[:6]))
            self.assertEqual(d["schedule"]["accepted"], 1)
            self.assertEqual(d["by_width"]["3"]["median_ns"]["vocab"], 3900)
            self.assertEqual(d["by_width"]["3"]["accepted"], 1)
            for bad in (row[: n - 1], [None] * n, row[1:] + [0], [-1] * n):
                with self.assertRaises(ValueError):
                    p.phases([row[:n], bad], events, k, 5)
        for i in (0, 2, 6, 7, 8, 9, 10):
            corrupt = row.copy()
            corrupt[i] += 2001
            with self.assertRaises(ValueError):
                p.phases([row, corrupt], events, "C", 5)

    def test_trace(self):
        data = {
            "events": [[1, 0]] * (p.SAMPLE - 2),
            "output": "a" * 64,
            "calls": 800,
            "kernel_ns": 1000,
            "by_name": {"y": [700, 900], "x": [100, 100]},
        }
        self.assertEqual(p.trace(data, "A")["top"][0], ["y", 700, 900])
        for key, value in (
            ("calls", 801),
            ("output", "x" * 64),
            ("kernel_ns", 999),
            ("events", []),
            ("by_name", {"bad/path": [800, 1000]}),
        ):
            with self.assertRaises(ValueError):
                p.trace({**data, key: value}, "C")


if __name__ == "__main__":
    unittest.main()
