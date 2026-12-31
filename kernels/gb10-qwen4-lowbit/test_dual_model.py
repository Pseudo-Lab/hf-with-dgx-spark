"""Reject incomplete scale payloads, changed packed weights and stale launches."""

import unittest

import dual_model_check as spec

PLAN = {"modes": {"84": {"layers": [84] * 80}}}


class TestDualModel(unittest.TestCase):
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
            self.assertEqual(width["bytes"], 20_986_626_424)
            self.assertEqual(width["scales"], 245760)
            self.assertLess(width["bpw"], 3)
        with self.assertRaises(ValueError):
            spec.storage(PLAN, spec.ARM, "wide2")

    def test_stripe_controls(self):
        old = {
            "matrix": 0,
            "words": "old",
            "packed": "p",
            "source": "x",
            "scales": "s",
            "table": "u",
            "bytes": 10000,
        }
        new = old | {"words": "new", "packed": "q", "table": "v", "bytes": 8624}
        for field in (
            "matrix",
            "source",
            "scales",
            "table",
            "words",
            "packed",
            "bytes",
        ):
            value = (
                "different" if field in ("matrix", "source", "scales") else old[field]
            )
            with self.assertRaises(ValueError):
                spec.compare({"matrices": [old]}, {"matrices": [new | {field: value}]})

    def test_select(self):
        d = {
            "sum_layer_medians_us": {
                "1": {"q44": 4.0, "q48": 2.0, "q84": 2.0, "q88": 6.0, "dual": 1.0},
                "8": {"q44": 0.0},
            }
        }
        self.assertEqual(spec.select(d), [4, 8])
        d["sum_layer_medians_us"]["1"]["q88"] = 1.9
        self.assertEqual(spec.select(d), [8, 8])
        d["sum_layer_medians_us"]["1"]["q88"] = float("inf")
        with self.assertRaises(ValueError):
            spec.select(d)

    def test_stamps(self):
        for i, tag in enumerate(spec.TAGS):
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=True),
                [
                    "lane_jobs",
                    "quint84_batch_up" if i else "dual84_batch_up",
                    "quint84_batch_down" if i else "dual84_batch_down",
                ]
                * 40,
            )
            prefix = "quint84_token_" if i else "dual84_token_"
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=False),
                [prefix + "up", prefix + "down"] * 40,
            )


if __name__ == "__main__":
    unittest.main()
