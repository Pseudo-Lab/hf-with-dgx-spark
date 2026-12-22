"""Check route selection, the prior answer commitment and paired budgets without CUDA."""

import unittest

import pair8_model_check as spec

PLAN = {"modes": {"84": {"layers": [84] * 80}}}


class Pair8Model(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(spec.WARPS, (4, 8))
        self.assertEqual(spec.ORDER, ("token", "pair8", "pair8", "token"))
        for tag in spec.TAGS:
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=True),
                ["lane_jobs", "quint84_batch_up", "quint84_batch_down"] * 40,
            )
            self.assertEqual(
                spec.calls(PLAN, spec.ARM, tag, grouped=False),
                [f"quint84_{tag}_up", f"quint84_{tag}_down"] * 40,
            )
        for tag in ("digits", "direct2", "packet2", "pair8d", "pair16"):
            with self.assertRaises(ValueError):
                spec.calls(PLAN, spec.ARM, tag, grouped=False)

    def test_prior(self):
        width = spec.dual.storage(PLAN, spec.ARM, spec.ARM)
        common = {
            "proof": "a" * 64,
            "tokens": 55,
            "fp32_logits": 70,
            "cache_values": 62,
            "quality": {"correct": 5},
            "panel": {"n": 450},
        }
        old = common | {"storage": {spec.ARM: width}}
        new = common | {
            "storage": {k: spec.storage(PLAN, spec.ARM, k) for k in spec.TAGS}
        }
        spec.unchanged(old, new)
        for k in common:
            with self.assertRaises(ValueError):
                spec.unchanged(old, new | {k: None})
        for k in spec.TAGS:
            with self.assertRaises(ValueError):
                spec.unchanged(
                    old, new | {"storage": new["storage"] | {k: width | {"bytes": 0}}}
                )

    def test_provenance(self):
        a = {"sign_words": "1" * 64, "lane_tables": "2" * 64}
        spec.matching(a | {"report": "3" * 64}, a)
        for k in a:
            with self.assertRaises(ValueError):
                spec.matching(a | {k: "0" * 64}, a)
            with self.assertRaises(ValueError):
                spec.matching({n: v for n, v in a.items() if n != k}, a)


if __name__ == "__main__":
    unittest.main()
