"""Adversarial size and tie checks for independently assigned words."""

import unittest

import dual_sweep_check as ck


class TestSweep(unittest.TestCase):
    def test_boundaries(self):
        common = {"input": "a" * 64, "scales": "b" * 64}
        refs = [common | {"candidates": {k: {"words": "c" * 64}}} for k in ck.SCHEMES]
        sample = {
            "input": "c" * 64,
            "groups": 8192,
            "expected": "d" * 64,
            "actual": "d" * 64,
            "tags": [8192] + [0] * 83,
            "ties": 1,
            "tree": 0,
            "tree_ties": 0,
        }
        row = {
            "matrix": 0,
            "source": "a" * 64,
            "scales": "b" * 64,
            "picks": ck.selection(0, 2048, 2048),
            "sample": "f" * 64,
            "stripe": sample,
            "dual": sample,
            "word_changes": 0,
            "tag_changes": 0,
        }
        self.assertEqual(ck.verify_row(row, 0, refs), 2048)
        for field, new in (
            ("matrix", 1),
            ("scales", "a" * 64),
            ("tag_changes", 1),
            ("picks", "a" * 64),
            ("word_changes", 1),
        ):
            with self.assertRaises(ValueError):
                ck.verify_row(row | {field: new}, 0, refs)
        for field, new in (
            ("tree_ties", 1),
            ("expected", "c" * 64),
            ("groups", 8191),
            ("ties", True),
            ("tags", [8191] + [0] * 83),
        ):
            with self.assertRaises(ValueError):
                ck.verify_row(row | {"dual": sample | {field: new}}, 0, refs)


if __name__ == "__main__":
    unittest.main()
