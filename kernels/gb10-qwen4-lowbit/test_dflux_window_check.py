"""Audit actual prefix offsets, width grouping and score records without torch."""

import copy
import hashlib
import struct
import unittest

import dflux_window_check as w


class Audit(unittest.TestCase):
    def setUp(self):
        n = w.duo.N - 2
        rows = [
            [min(7, n - i), struct.pack("<7f", *([1.0] * 7)).hex()] for i in range(n)
        ]
        self.values = w.windows(rows)
        events = w.decision.path(self.values, 8)
        sizes = w.lengths(events)
        self.assertEqual(sizes[:3], [1, 8, 8])
        total = sum(sizes)
        self.block = len(sizes)
        self.single = sum(x == 1 for x in sizes)
        h = {k: "0" * 64 for k in w.FIELDS}
        h["prob"] = hashlib.sha256(bytes.fromhex(rows[0][1]) * self.block).hexdigest()
        self.full = {"hashes": h.copy(), "rows": rows}
        self.item = {
            "hashes": h,
            "events": events,
            "comparison": {
                k: [h[k], [0] * (self.block if k in ("guess", "prob") else total)]
                for k in h
            },
        }

    def test_counts(self):
        row = w.compare(self.item, self.full, self.values, 8)
        self.assertTrue(row["matches_replay"])
        self.assertEqual(row["fields"]["guess"]["rows"], self.block)
        self.assertEqual(row["fields"]["hidden"]["by_width"]["1"][0], self.single)
        self.item["hashes"]["fc"] = "4" * 64
        self.item["comparison"]["fc"][1][4] = 19
        row = w.compare(self.item, self.full, self.values, 8)
        self.assertEqual(row["fields"]["fc"]["by_width"]["8"][1:], [1, 19])

    def test_reject(self):
        for field, val in (
            ("hidden", -1),
            ("value", 5121),
            ("prob", 8),
            ("key", True),
            ("guess", 1),
            ("fc", 7),
        ):
            changed = copy.deepcopy(self.item)
            changed["comparison"][field][1][0] = val
            with self.assertRaises(ValueError):
                w.compare(changed, self.full, self.values, 8)
        self.full["rows"][8][1] = "00" * 28
        with self.assertRaises(ValueError):
            w.compare(self.item, self.full, self.values, 8)

    def test_bounds(self):
        for i, val in (
            (0, -1),
            (0, 2),
            (0, 1.0),
            (1, "ff" * 28),
            (1, "0" * 54),
            (1, "A" * 56),
        ):
            last = [[0, "00" * 28]]
            last[0][i] = val
            with self.assertRaises(ValueError):
                w.windows(last, 3)


if __name__ == "__main__":
    unittest.main()
