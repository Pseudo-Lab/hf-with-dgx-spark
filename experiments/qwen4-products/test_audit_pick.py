"""Negative controls for exact choices and the matched timing record."""

import copy
import unittest

import audit_pick as a
import pick_plan as plan


class Audit(unittest.TestCase):
    def test_graph_and_host_readings(self):
        s = {"block": 0, "arm": "rust", "graph_ms": 0.5, "wall_ns": 350000}
        a.check_sample(s, 0, "rust")
        for key, value in (
            ("block", 1),
            ("arm", "bfloat16"),
            ("graph_ms", float("nan")),
            ("wall_ns", 0),
            ("wall_ns", True),
            ("graph_ms", -1),
        ):
            with self.assertRaises(ValueError):
                a.check_sample({**s, key: value}, 0, "rust")

    def test_selector_and_timing(self):
        gold = {"cache": {"keys": "ok"}, "output": "confirmed"}
        h = [[3, 3, 2, 0, None]]
        good = {
            "index": 7,
            "mode": "rust",
            "calls": 1,
            "trace": a.edit.digest(h),
            "first_ns": 100,
            "last_ns": 200,
            "total_ns": 300,
            "outer_ns": 500,
            "raw_ns": 510,
            "cache": a.edit.digest(gold["cache"]),
            "output": "confirmed",
        }
        a.validate(good, 7, "rust", h, gold, False)
        for k, v in (
            ("index", 6),
            ("mode", "float32"),
            ("calls", 0),
            ("trace", "x"),
            ("last_ns", 301),
            ("output", "unconfirmed"),
            ("cache", "other"),
        ):
            with self.assertRaises(ValueError):
                a.validate({**good, k: v}, 7, "rust", h, gold, False)

    def test_validation_does_not_replace_timing(self):
        gold = {"logits": "a", "tokens": 17}
        h = [[3, 3, 2, 0, None]]
        row = {
            "index": 1,
            "mode": "bfloat16",
            "calls": 1,
            "proof": copy.deepcopy(gold),
            "trace": a.edit.digest(h),
            "audit_ns": 230,
        }
        a.validate(row, 1, "bfloat16", h, gold, True)
        with self.assertRaises(ValueError):
            a.validate({**row, "total_ns": 230}, 1, "bfloat16", h, gold, True)
        row["proof"]["logits"] = "b"
        with self.assertRaises(ValueError):
            a.validate(row, 1, "bfloat16", h, gold, True)

    def test_duplicate_order(self):
        rows = [{"index": i, "mode": m} for i, m in plan.order()]
        a.verify_order(rows, False)
        rows[-1] = rows[-2]
        with self.assertRaises(ValueError):
            a.verify_order(rows, False)


if __name__ == "__main__":
    unittest.main()
