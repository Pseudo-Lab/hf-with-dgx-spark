"""Full-model payload accounting and independent kernel dispatch rules."""

import unittest

import radix_model_check as check

PLAN = {"modes": {"84": {"layers": [84] * 80}}}


class Layout(unittest.TestCase):
    def test_sizes(self):
        rows = {
            "packet2": (25818328184, 20986490744, 21288479864),
            "packet3": (28378385656, 23546548216, 23848537336),
        }
        for name, expected in rows.items():
            values = [check.storage(PLAN, name, q) for q in check.TAGS]
            self.assertEqual([v["bytes"] for v in values], list(expected))
            self.assertEqual(sum(v["bpw"] <= 3 for v in values), int(name == "packet2"))
            self.assertEqual(values[2]["codes"] - values[1]["codes"], 301989120)
        for tag in ("packed3", "packet3", "unknown"):
            with self.assertRaises(ValueError):
                check.storage(PLAN, "packet2", tag)
        with self.assertRaises(ValueError):
            check.schedule({"modes": {"84": {"layers": [84] * 79}}}, "packet3")

    def test_forward_reverse(self):
        self.assertEqual(
            check.ORDER, ("wide2", "packet2", "packed2", "packed2", "packet2", "wide2")
        )
        for tag, stem, token in zip(
            check.TAGS,
            ("sign128_32", "radix84", "sign128_23"),
            (False, True, True),
            strict=True,
        ):
            single = stem + ("_token" if token else "")
            for name in check.ARMS:
                self.assertEqual(
                    check.calls(PLAN, name, tag, grouped=False),
                    [single + "_up", single + "_down"] * 40,
                )
                self.assertEqual(
                    check.calls(PLAN, name, tag, grouped=True),
                    ["lane_jobs", stem + "_batch_up", stem + "_batch_down"] * 40,
                )

    def test_controls(self):
        # Both arms use the identical expert matrices, changing only the PLE.
        refs = (
            None,
            {"a": {"verified": "x"}},
            {"verified": "y"},
            None,
            PLAN,
            {"verified": "z"},
            {"e": {"verified": "a"}},
        )
        a, b = [check.identities(refs, arm) for arm in check.ARMS]
        self.assertEqual(a | {"arm": "packet3"}, b)
        self.assertEqual(a["assignment"], ["84"] * 40)
        self.assertEqual(a["fit_all"], "y")
        with self.assertRaises(ValueError):
            check.matched({})


if __name__ == "__main__":
    unittest.main()
