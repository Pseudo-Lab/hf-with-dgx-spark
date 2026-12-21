"""Mutation tests for grouped verifier timing and proof identity."""

import copy
import unittest

import spark_cohort_check as c


class Check(unittest.TestCase):
    def setUp(self):
        control = [
            {"tokens": 256, "output": str(x), "logits": "abc", "cache": "xyz"}
            for x in range(8)
        ]
        self.gold = {}
        for t, _ in c.ROUNDS:
            for g in c.GROUPS:
                self.gold[t, g] = {
                    "round": t,
                    "group": g,
                    "plans": c.calls(g),
                    "slots": [[x, 0, 255] for x in range(8)],
                    "proof": copy.deepcopy(control),
                    "commits": ["1" * 8] * 255,
                }
        self.control = control
        self.times = [
            {
                "round": t,
                "group": g,
                "commits": ["1" * 8] * 255,
                "ids": c.output(control),
                "ns": 1000 if g == 4 else 800,
            }
            for t, g in c.sequence()
        ]

    def test_full_vocabulary_has_no_screen_index(self):
        for name in c.PROFILES:
            with self.subTest(profile=name):
                settings = c.config(name)["settings"]
                self.assertIs(settings["screen_head"], False)
                self.assertNotIn("screen_bits", settings)

    def test_lengths(self):
        p = self.gold[2, 8]
        self.assertEqual(c.proof(p, self.control, 2, 8), [255, 2040, 2040])
        with self.assertRaises(ValueError):
            c.cohort.steps(p["commits"], self.control, 8, deep=True)
        for key, x in (
            ("plans", 80),
            ("round", 1),
            ("group", 4),
            ("slots", []),
            ("commits", ["4" * 8] * 64),
        ):
            with self.assertRaises(ValueError):
                c.proof(p | {key: x}, self.control, 2, 8)
        for key in ("output", "logits", "cache", "tokens"):
            q = copy.deepcopy(p)
            q["proof"][-1][key] = "bad"
            with self.assertRaises(ValueError):
                c.proof(q, self.control, 2, 8)

    def test_balance(self):
        self.assertEqual(len(self.times), 24)
        for t, _ in c.ROUNDS:
            order = [a["group"] for a in self.times if a["round"] == t]
            self.assertEqual(order[::2].count(8), 2)
            self.assertEqual(order[1::2].count(4), 2)
        rates = c.rates(c.check_clocks(self.times, self.gold, True), 2048)
        self.assertEqual(rates["wins"], 12)
        self.assertAlmostEqual(rates["paired_p50"], 0.2)
        self.assertAlmostEqual(rates["reduction"], 0.2)
        self.assertAlmostEqual(rates["8"]["pooled"], 2048 * 1e9 / 800)

    def test_order_and_replay(self):
        for key, v in (
            ("round", 2),
            ("group", 8),
            ("ns", True),
            ("ids", []),
            ("commits", []),
        ):
            with self.assertRaises(ValueError):
                c.check_clocks(
                    [self.times[0] | {key: v}, *self.times[1:]], self.gold, True
                )
        with self.assertRaises(ValueError):
            c.check_clocks(self.times[:-1], self.gold, True)
        prompt = [x | {"slots": 8} for x in self.times]
        c.check_clocks(prompt, self.gold, False)
        prompt[-1]["slots"] = 4
        with self.assertRaises(ValueError):
            c.check_clocks(prompt, self.gold, False)


if __name__ == "__main__":
    unittest.main()
