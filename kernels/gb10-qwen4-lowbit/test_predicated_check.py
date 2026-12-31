"""Offline checks for the matched attention code objects and ABBA schedule."""

import unittest

import predicated_check as c


class Predicated(unittest.TestCase):
    def test_swapped_label(self):
        data = {
            "predecessor": c.PREVIOUS,
            "ptx": dict(zip(c.ORDER, (c.BEFORE, c.AFTER), strict=True)),
        }
        data["arms"] = {k: {"ptx": v} for k, v in data["ptx"].items()}
        c.identities(data, False)
        for field in c.ORDER:
            item = data["arms"][field]
            old = item["ptx"]
            item["ptx"] = c.AFTER if field == c.ORDER[0] else c.BEFORE
            with self.assertRaises(ValueError):
                c.identities(data, False)
            item["ptx"] = old
        data["predecessor"] = "f" * 40
        with self.assertRaises(ValueError):
            c.identities(data, False)

    def test_schedule(self):
        runs = [
            {"layout": k, "ns": v, "events": [{"first_ns": 1000000}]}
            for k, v in zip(c.TRIALS, (4, 2, 4, 8), strict=True)
        ]
        row = c.summary(runs)
        self.assertEqual(row["speedup"], 2)
        self.assertEqual(row["pairs"], [2, 2])
        self.assertEqual(row["tokens"], 32 * 512)
        self.assertEqual(row["branch"]["first_ms"], 1)
        runs.reverse()
        runs[0], runs[1] = runs[1], runs[0]
        with self.assertRaises(ValueError):
            c.summary(runs)


if __name__ == "__main__":
    unittest.main()
