"""Reject incomplete scale payloads, changed packed weights and stale launches."""

import unittest

import stripe_model_check as spec

PLAN = {"modes": {"84": {"layers": [84] * 80}}}


class TestStripeModel(unittest.TestCase):
    def test_record(self):
        rows = [
            {
                "matrix": j,
                "bytes": 300 + j,
                "table": str(j),
                "words": str(j),
                "load_ns": 1,
            }
            for j in range(80)
        ]
        refs = [
            {
                "projections": [
                    {k: v for k, v in r.items() if k != "load_ns"} | {"bf16": "test"}
                    for r in rows[j : j + 2]
                ]
            }
            for j in range(0, 80, 2)
        ]
        self.assertEqual(spec.same(rows, refs), 80)
        for k in ("words", "table", "bytes", "matrix", "load_ns"):
            original = rows[-1][k]
            rows[-1][k] = False
            with self.assertRaises(ValueError):
                spec.same(rows, refs)
            rows[-1][k] = original
        with self.assertRaises(ValueError):
            spec.same(rows[:-1], refs)

    def test_budget(self):
        for tag in spec.TAGS:
            width = spec.storage(PLAN, spec.ARM, tag)
            self.assertEqual(width["bytes"], 20_986_736_504)
            self.assertEqual(width["scales"], 245760)
            self.assertLess(width["bpw"], 3)
        with self.assertRaises(ValueError):
            spec.storage(PLAN, spec.ARM, "wide2")

    def test_stamps(self):
        for i, tag in enumerate(spec.TAGS):
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=True),
                ["lane_jobs", "stripe84_batch_up", "stripe84_batch_down"] * 40,
            )
            prefix = "stripe84_token_" if i else "stripe84_"
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=False),
                [prefix + "up", prefix + "down"] * 40,
            )


if __name__ == "__main__":
    unittest.main()
