"""Exercise the ABBA comparison with numeric controls and adverse counter changes."""

import unittest

import spark_startup_check as check


class Startup(unittest.TestCase):
    def setUp(self):
        self.records = []
        for j, reuse in enumerate(check.ORDER):
            graphs = [
                {
                    "width": n,
                    "commits": n,
                    "prefix_sum": n * (n + 1) // 2,
                    "reference_steps": n,
                    "forwards": 3 if reuse else n,
                    "snapshot_bytes": 100 * 2**20 if reuse else 0,
                    "time_ns": int((1 if reuse else 3) * 1e9),
                }
                for n in check.WIDTHS
            ]
            self.records.append(
                {
                    "startup": {
                        "index": j,
                        "reuse": reuse,
                        "elapsed_ns": (10 if reuse else 22) * 10**9,
                        "graphs": graphs,
                    },
                    "total_seconds": 3,
                }
            )

    def test_counts(self):
        result = check.compare(self.records)
        self.assertEqual(result["standard"]["commits"], 448)
        self.assertEqual(result["reuse"]["forwards"], 18)
        self.assertEqual(result["wide"]["ratios"], [3.0, 3.0])
        self.assertEqual(result["elapsed"]["speedup"], 2.2)

    def test_missing_checks(self):
        r = self.records[1]["startup"]["graphs"][2]
        for key in r:
            old = r[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                r[key] = 0
                check.compare(self.records)
            r[key] = old

    def test_schedule(self):
        self.records.reverse()
        with self.assertRaises(ValueError):
            check.compare(self.records)

    def test_clocks(self):
        self.records[2]["total_seconds"] = 5
        with self.assertRaises(ValueError):
            check.compare(self.records)


if __name__ == "__main__":
    unittest.main()
