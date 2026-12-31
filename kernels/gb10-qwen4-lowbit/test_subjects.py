"""Test paired evaluation independently of the GPU and cached question text."""

import unittest
from unittest.mock import patch

import subject_check as check

e = check.effects


class Comparisons(unittest.TestCase):
    def test_paired(self):
        self.assertEqual(e.exact(0, 0), 1)
        self.assertEqual(e.exact(5, 0), 1 / 16)
        self.assertEqual(e.exact(1, 7), 18 / 256)
        self.assertEqual(e.exact(20, 21), e.exact(21, 20))
        self.assertEqual(e.holm({"a": 0.02, "b": 0.03}), {"a": 0.04, "b": 0.04})
        self.assertEqual(e.holm({"a": 0.8, "b": 0.5}), {"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            e.exact(2, False)

    def test_stratified(self):
        with patch.object(e, "REPEATS", 160):
            self.assertEqual(e.band([1] * 500 + [-1] * 500), [0, 0])
            self.assertEqual(e.band([1] * 1000), [100, 100])
            with self.assertRaises(ValueError):
                e.band([0] * 999)

    def test_graphs(self):
        for arm in ("packet", "parity"):
            self.assertEqual(sum(check.expected_graphs(arm).values()), 720)
        self.assertEqual(check.expected_graphs("packet")["radix84_token_down"], 40)

    def test_changed_cache(self):
        a, _b = self.pair()
        other = a | {"cache": {"changed": True}}
        with self.assertRaises(ValueError):
            check.paired([a], [other], lossless=True)
        check.paired([a], [other])
        with self.assertRaises(ValueError):
            check.paired([a], [a | {"letter": "B"}])
        with self.assertRaises(ValueError):
            check.paired([a], [a | {"output": "e" * 64}])

    def pair(self):
        a = {
            "input": "a" * 64,
            "output": "b" * 64,
            "logits": "c" * 64,
            "cache": {},
            "tokens": 2,
            "eos": True,
            "correct": True,
            "first_correct": False,
            "choice_correct": True,
            "letter": "C",
            "first": "other",
            "choice": "C",
            "letters": [1.0, 0.0, 3.0, 2.0],
        }
        b = {
            "input": a["input"],
            "output": a["output"],
            "tokens": 2,
            "eos": True,
            "first": 10,
            "last": 11,
            "total": 30,
        }
        return a, b

    def test_rows(self):
        a, b = self.pair()
        item = ["Marketing", 0, 112, a["input"]]
        with patch.object(check.ev, "cache_size", return_value=7) as size:
            self.assertEqual(check.validate_row(a, b, item, "C"), (7, {"C"}))
            size.assert_called_once_with({}, 113)
            for values in (
                {"correct": False},
                {"choice": "B"},
                {"letters": [1.0, 0.0, 3.0, float("nan")]},
                {"tokens": True},
                {"first": "B"},
            ):
                with self.assertRaises(ValueError):
                    check.validate_row(a | values, b, item, "C")
            for values in (
                {"last": 9},
                {"first": 0},
                {"tokens": 3},
                {"input": "a"},
                {"eos": False},
            ):
                with self.assertRaises(ValueError):
                    check.validate_row(a, b | values, item)
            with self.assertRaises(ValueError):
                check.validate_row(a, b, item, "B")


if __name__ == "__main__":
    unittest.main()
