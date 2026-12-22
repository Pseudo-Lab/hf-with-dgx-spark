"""Order-independent subsets and first divergent logit checks."""

import copy
import unittest

import lane_impact_check as audit


class TestSubset(unittest.TestCase):
    def test_minimal(self):
        self.assertEqual(audit.minimal([4, 3, 7]), [3, 4])
        self.assertEqual(audit.minimal([1, 3, 4, 6, 7]), [1, 4])
        self.assertEqual(audit.minimal([]), [])

    def test_changes(self):
        tree = {"witnesses": [{"matrix": x} for x in (56, 72, 77)]}
        seq = [tuple(audit.changes(x, tree)) for x in audit.ORDER]
        self.assertEqual(len(set(seq)), 8)
        self.assertEqual(seq[0], seq[-1])
        self.assertEqual(seq[-2], (56, 72, 77))
        self.assertEqual(audit.changes(5, tree), [56, 77])
        for bad in (False, 8, -1):
            with self.assertRaises(ValueError):
                audit.changes(bad, tree)

    def test_original_sample(self):
        row = {
            "canonical": "s",
            "stores": {"packed2": {"sha256": "k"}},
            "input": "b",
            "layer": 0,
            "side": "x",
        }
        base = {"sample": "first", "matrices": [row]}
        cpu = {
            "sample": {"bits": {"2": {"first": "first", "last": "last"}}},
            "matrices": [row | {"bits": {"2": {"first": "s"}}}],
        }
        audit.original_weights(base, base, cpu)
        with self.assertRaises(ValueError):
            audit.original_weights(base | {"sample": "last"}, base, cpu)

    def test_logits(self):
        x = {
            "index": 5,
            "prompt": 13,
            "cache": 0,
            "result": {
                "output_sha256": "a",
                "logits_sha256": "x",
                "task": "ko",
                "subject": "x",
                "row": 0,
                "ids_sha256": "c",
                "length": 4,
                "correct": True,
                "eos": True,
            },
        }
        y = copy.deepcopy(x)
        y["result"].update(output_sha256="b", logits_sha256="y", correct=False)
        row = {
            "common": 2,
            "first_logits": 1,
            "changed": 3,
            "step": {
                "former_first": True,
                "before": [5.0, 5.0],
                "after": [4.0, 5.0],
                "changed": 1,
                "linf": 1.0,
            },
        }
        audit.divergence(x, y, row)
        for k, bad in (
            ("common", 4),
            ("first_logits", 2),
            ("first_logits", None),
            ("changed", 0),
            ("step", None),
        ):
            with self.assertRaises(ValueError):
                audit.divergence(x, y, row | {k: bad})
        for k, bad in (("former_first", False), ("after", [5.0, 5.0]), ("linf", 0.1)):
            with self.assertRaises(ValueError):
                audit.divergence(x, y, row | {"step": row["step"] | {k: bad}})


if __name__ == "__main__":
    unittest.main()
