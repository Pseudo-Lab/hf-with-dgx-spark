"""Negative tests for graph identity and the three-arm schedule."""

import unittest
from collections import Counter
from copy import deepcopy

import check_hf_delta_graphs as check


class Capture(unittest.TestCase):
    def test_balance(self):
        for i in check.routes.INDICES:
            rows = list(check.timing(i))
            self.assertEqual(len(rows), 36)
            self.assertEqual(
                Counter(rows),
                Counter({(p, x): 6 for p in check.POLICIES for x in "ab"}),
            )
            for j in range(0, 36, 6):
                self.assertEqual(rows[j : j + 3], rows[j + 3 : j + 6][::-1])
        self.assertEqual(check.recorded(0), check.recorded(7)[::-1])
        self.assertEqual(check.recorded(3), check.recorded(4)[::-1])

    def test_caps(self):
        self.assertEqual(check.answer_limit("4096-table"), 512)
        self.assertEqual(check.answer_limit("4096-explain"), 256)
        with self.assertRaises(ValueError):
            check.answer_limit("prefix2048")

    def test_identity(self):
        ref = {"proof": {x: {"control": x, "jobs": x, "logits": x} for x in "ab"}}
        table = {
            k: {
                "layers": 40,
                "bytes": 42,
                "prepare_ns": 42,
                "delta": dict(v),
                **deepcopy(ref),
            }
            for k, v in check.CAPTURE.items()
        }
        check.verify_graphs(table, ref, 257)
        for key, v in (
            ("delta", {}),
            ("delta", {"fused_delta_prepare": 29}),
            ("layers", 39),
            ("bytes", 0),
            ("proof", {}),
        ):
            with self.assertRaises(ValueError):
                check.verify_graphs(
                    {**table, "fused": {**table["fused"], key: v}}, ref, 257
                )
        table["separate"]["proof"]["b"]["logits"] = "a"
        with self.assertRaises(ValueError):
            check.verify_graphs(table, ref, 257)


if __name__ == "__main__":
    unittest.main()
