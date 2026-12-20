"""Negative and boundary cases. Run without a CUDA runtime."""

import unittest

import budgets
import mix23_check as fit
import mix23_model_check as check


def fixtures():
    return [
        {
            "candidates": {
                k: {"loss": v}
                for k, v in zip(fit.SCHEMES, (800 - i, 800 + i, 400), strict=True)
            },
            "energy": 1000.0,
        }
        for i in range(80)
    ]


class Budget(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(fit.count(), 8)
        self.assertEqual(fit.storage(8)["bytes"], 20_986_461_304)
        self.assertLess(8 * fit.storage(8)["bytes"], 3 * budgets.PARAMETERS)
        self.assertGreater(8 * fit.storage(7)["bytes"], 3 * budgets.PARAMETERS)
        self.assertEqual(fit.ple(3) - fit.ple(2), 2_560_057_472)
        self.assertEqual(
            fit.storage(0, 3)["bytes"], check.base.size("packed2", scheme="cross128")
        )
        self.assertEqual(
            fit.storage(40, 3)["bytes"], check.base.size("packed2", scheme="same")
        )
        with self.assertRaises(ValueError):
            fit.storage(-1)
        with self.assertRaises(ValueError):
            fit.storage(8, True)

    def test_rank(self):
        rows = fixtures()
        plan = fit.select(rows)
        self.assertEqual(plan["layers"], list(range(32, 40)))
        self.assertEqual(plan["schedule"], ["cross128"] * 32 + ["same"] * 8)
        rows[0]["candidates"]["walsh"]["loss"] = 100
        plan = fit.select(rows)
        self.assertEqual(plan["layers"], [0, *range(33, 40)])
        self.assertEqual(plan["schedule"][0], "walsh")
        self.assertAlmostEqual(
            plan["options"][0]["scores"]["walsh"], (200 + 801) / 3000
        )
        # The schedule depends on the difference to the wider baseline,
        # not the standalone loss. Ties prefer lower layer indices.
        rows = [fixtures()[0] for _ in range(80)]
        self.assertEqual(fit.select(rows)["layers"], list(range(8)))
        rows[78] = fixtures()[0]
        rows[78]["candidates"]["cross128"]["loss"] = 680
        self.assertEqual(fit.select(rows)["layers"], [*range(7), 39])

    def test_routes(self):
        rows = fixtures()
        rows[0]["candidates"]["walsh"]["loss"] = 100
        plan = fit.select(rows)
        self.assertEqual(check.schedule(plan, "mix2"), check.schedule(plan, "mix3"))
        self.assertEqual(check.schedule(plan, "cross2"), ["cross128"] * 40)
        calls = check.calls(plan, "mix2", "packed2", grouped=False)
        self.assertEqual(len(calls), 80)
        self.assertEqual(calls.count("sign128_23_token_down"), 32)
        self.assertEqual(calls.count("lane25_up"), 7)
        self.assertEqual(calls[:2], ["walsh25_up", "walsh25_down"])
        pref = check.calls(plan, "mix2", "wide2", grouped=True)
        self.assertEqual(len(pref), 120)
        self.assertEqual(pref.count("lane_jobs"), 40)
        self.assertEqual(pref.count("sign128_32_batch_down"), 32)
        with self.assertRaises(ValueError):
            check.storage(plan, "mix4", "wide2")
        with self.assertRaises(ValueError):
            check.factorial({})

    def test_checked_ple(self):
        grams = {
            "full": [
                {
                    "shard": i,
                    "source": str(i),
                    "records": [{"config": "w2-signed", "packed": {"weight": str(i)}}],
                }
                for i in range(128)
            ]
        }
        rows = [
            dict(
                check.packed(grams, i, 2),
                ns=3,
                calls=check.ple.calls(check.ple.tables.BLOCK, 2, True, "D"),
            )
            for i in range(128)
        ]
        d = {"shards": rows, "ple_ns": 500}
        self.assertGreater(check.embedding(d, grams, 2), 0)
        rows[55]["calls"] = {}
        with self.assertRaises(ValueError):
            check.embedding(d, grams, 2)
        rows[55]["calls"] = rows[54]["calls"]
        rows[55]["packed"] = rows[54]["packed"]
        with self.assertRaises(ValueError):
            check.embedding(d, grams, 2)


if __name__ == "__main__":
    unittest.main()
