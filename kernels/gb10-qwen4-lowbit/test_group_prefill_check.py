"""Malformed queue timing must not give a false first-token improvement."""

import unittest

import group_prefill_check as c


class Report(unittest.TestCase):
    def test_events(self):
        wave = {
            "events": [[1 + i // 8, 6] for i in range(32)],
            "elapsed": 10,
            "tokens": "a" * 64,
        }
        c.timing(wave, "emit")
        with self.assertRaises(ValueError):
            c.timing(wave, "graph")
        wave["events"][8:10] = [[3, 6], [3, 6]]
        with self.assertRaises(ValueError):
            c.timing(wave, "emit")
        for bad in (True, 0, -1, 6, 11):
            wave["events"] = [[bad, 6]] * 32
            with self.assertRaises(ValueError):
                c.timing(wave, "padded")

    def test_cost(self):
        wave = {
            "events": [[1 + i // 8, 6] for i in range(32)],
            "elapsed": 10,
            "tokens": "a" * 64,
        }
        r = c.stats([{"waves": [wave] * 4}] * 2)
        self.assertEqual(r["first_ms"]["median"], 2.5 / 1e6)
        self.assertEqual(r["gap_ms"]["p95"], 5 / 1e6)
        self.assertEqual(r["seconds"], 40 / 1e9)
        self.assertEqual(c.quantiles(list(range(1, 21)))["p95"], 19 / 1e6)


if __name__ == "__main__":
    unittest.main()
