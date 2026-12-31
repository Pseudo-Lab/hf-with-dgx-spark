"""Detect changes in generation, history, coverage and crossover order."""

import unittest
from copy import deepcopy

import compact_suffix_check as c


class Compact(unittest.TestCase):
    def setUp(self):
        self.answer = {
            "cache": {"state": 1},
            "tokens": 8,
            "logits": "b" * 64,
            "output": "c" * 64,
        }
        self.trace = {"periodic": 0, "widths": {"4": [2, 7]}, "history": "a" * 64}
        self.gold = dict.fromkeys(c.CASES, self.answer)
        self.traces = dict.fromkeys(c.CASES, self.trace)
        self.key = "32768-table"
        result = {
            "output": self.answer,
            "trace": self.trace,
            "calls": c.source.expected(self.key, "B"),
        }
        self.record = {
            "input": c.source.text.PINS[self.key],
            "proof": {mode: deepcopy(result) for mode in c.ARMS},
        }
        self.rows = [
            {
                "mode": m,
                "case": k,
                "first_ns": 500,
                "last_ns": 1500 if m == "compact" else 2500,
                "total_ns": 3000,
                "calls": c.source.expected(k, "B"),
                "output": "c" * 64,
                "cache": c.ev.fingerprint(self.answer["cache"]),
                "trace": self.trace,
            }
            for m, k in c.schedule()
        ]

    def test_clocks(self):
        result = c.timing(self.rows, self.gold, self.traces)
        self.assertEqual(len(self.rows), 48)
        self.assertEqual(result["all"]["decode"]["wins"], 24)
        self.assertEqual(result["all"]["decode"]["ratio"], 2)
        self.assertEqual(result["all"]["total"]["ratio"], 1)
        self.assertEqual(result["cases"][self.key]["score_grids"], 40)
        self.assertEqual(
            c.capture()["128"], {"capacity": 32768, "queries": 16, "calls": 240}
        )

    def test_proofs(self):
        self.assertEqual(c.result(self.key, self.record, self.answer), self.trace)
        for key in ("cache", "logits", "output"):
            sample = deepcopy(self.record)
            sample["proof"]["compact"]["output"][key] = None
            with self.assertRaises(ValueError):
                c.result(self.key, sample, self.answer)

    def test_clocks_and_trace(self):
        for key, val in (
            ("mode", "compact"),
            ("cache", "0" * 64),
            ("calls", {}),
            ("trace", {}),
            ("first_ns", True),
            ("last_ns", 3001),
            ("output", "a" * 64),
        ):
            rows = deepcopy(self.rows)
            rows[0][key] = val
            with self.assertRaises(ValueError):
                c.timing(rows, self.gold, self.traces)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            c.timing(self.rows[:-1], self.gold, self.traces)
        sample = deepcopy(self.record)
        sample["proof"]["ordinary"]["trace"]["periodic"] = 1
        with self.assertRaises(ValueError):
            c.result(self.key, sample, self.answer)


if __name__ == "__main__":
    unittest.main()
