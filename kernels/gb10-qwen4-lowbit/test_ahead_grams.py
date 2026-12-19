"""Negatives for the six-worker PLE overlap experiment."""

import unittest

import ahead_grams_check as check
import evidence as ev


class TestAhead(unittest.TestCase):
    def test_stack(self):
        self.assertEqual(
            check.ORDER, ("off", "recent", "ahead", "ahead", "recent", "off")
        )
        for mode in check.ORDER:
            cfg = check.policy(mode)
            self.assertEqual(cfg["ahead_grams"], mode == "ahead")
            self.assertEqual(cfg["graph_grams"], None if mode == "off" else "recent")
            self.assertEqual(cfg["draft"]["cycle_width"], 512)
            self.assertEqual(cfg["qsa_fixed"], 8)

    def test_summary(self):
        mock = {"proof": {k: {"tokens": 50} for k in check.link.CASES}}
        values = (200, 100, 50, 40, 40, 80)
        rows = [
            {
                v: {
                    k: {"ms": ms, "trace": k, "io": {"major": 1}}
                    for k in check.link.CASES
                }
                for v in check.VISITS
            }
            for ms in values
        ]
        d = check.summary(rows, mock)["aggregate"]["first"]["all"]
        self.assertEqual(d["tokens"], 150)
        self.assertEqual(d["major"], [3] * 6)
        self.assertEqual(d["ratios"]["off_recent"]["pairs"], [2, 2])
        self.assertEqual(d["ratios"]["off_ahead"]["pairs"], [4, 2])
        self.assertAlmostEqual(d["ratios"]["recent_ahead"]["pooled"], 140 / 90)
        with self.assertRaises(ValueError):
            check.summary(rows[:-1], mock)
        rows[5]["repeat"]["struct"]["trace"] = "x"
        with self.assertRaises(ValueError):
            check.summary(rows, mock)

    def test_trace(self):
        gold = {"tokens": 513, "output": "1" * 64, "cache": {"a": 1}}
        item = {
            "case": "struct",
            "output": gold["output"],
            "cache": ev.fingerprint(gold["cache"]),
            "io": {
                "lookups": 32,
                "requests": 3,
                "pages": 60,
                "accepted": 60,
                "partial_or_failed": 0,
                "major": 1,
                "read_bytes": 4096,
            },
            "history": [[511, 511, 511, 510]],
            "cycles": [0],
            "paired": [],
            "groups": [[0, 98, 8]],
            "first_ns": 1,
            "last_ns": 2,
            "total_ns": 3,
        }

        def test(arm="ahead", **kw):
            return check.verify_row(item | kw, "struct", gold, {}, arm)

        self.assertEqual(test()["long"], 1)
        for bad in (
            {"cycles": []},
            {"groups": []},
            {"paired": [0]},
            {"output": "a" * 64},
            {"first_ns": 2},
            {"cache": ""},
            {"arm": "off"},
        ):
            with self.subTest(**bad), self.assertRaises(ValueError):
                test(**bad)


if __name__ == "__main__":
    unittest.main()
