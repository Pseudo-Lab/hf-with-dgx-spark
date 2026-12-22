"""Offline checks for alternating conversion trials and verified launch counts."""

import unittest

import survivor_check as c


def synthetic():
    def row(sample):
        mode, bits, *_ = sample
        key = f"survivor_{mode}{bits}"
        return {
            "sample": list(sample),
            "source": "1" * 64,
            "result": "2" * 64,
            "times": [
                {
                    "arm": arm,
                    "result": "2" * 64,
                    "ns": 1000 if arm == "A" else 500,
                    "calls": {} if arm == "A" else {key: 4 if mode == "ple" else 8},
                }
                for arm in c.ORDER
            ],
        }

    return [row(sample) for sample in c.experiments()]


class Panel(unittest.TestCase):
    def test_inventory_and_time(self):
        raw = synthetic()
        totals = c.paired(raw)
        self.assertEqual(totals.keys(), c.THREADS.keys())
        for k, v in totals.items():
            self.assertEqual(v["speedup"], 2)
            self.assertEqual(v["count"], 6 if "_ple" in k else 8)
            self.assertEqual(v["count"], v["faster"])

    def test_mismatch(self):
        for label, value in (
            ("arm", "A"),
            ("result", "3" * 64),
            ("ns", 0),
            ("ns", True),
            ("calls", {}),
        ):
            data = synthetic()
            data[0]["times"][1][label] = value
            with self.subTest(field=label), self.assertRaises(ValueError):
                c.paired(data)

    def test_drop_last(self):
        data = synthetic()
        with self.assertRaises(ValueError):
            c.paired(data[:-1])
        data[-1]["times"].pop()
        with self.assertRaises(ValueError):
            c.paired(data)


if __name__ == "__main__":
    unittest.main()
