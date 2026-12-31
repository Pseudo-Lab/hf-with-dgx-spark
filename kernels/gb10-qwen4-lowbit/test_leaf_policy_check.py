"""Adversarial checks for verified MTP siblings."""

import unittest
from collections import Counter
from copy import deepcopy

import leaf_policy_check as c


class Protocol(unittest.TestCase):
    def test_balanced(self):
        pairs = list(c.order())
        self.assertEqual(len(pairs), 32)
        for key in c.CASES:
            x = [a for k, a in pairs if k == key]
            self.assertEqual(Counter(x), dict.fromkeys(c.ARMS, 4))
            for i in range(4):
                self.assertEqual(set(x[i::4]), set(c.ARMS))
            self.assertEqual(
                len({(x[i], x[i + 1]) for i in range(len(x) - 1) if i % 4 != 3}), 12
            )

    def test_choice(self):
        r = {
            "trace": {
                "history": [[2, 2, 2, 0], [1, 1, 0, 0]],
                "groups": [],
                "paired": [],
                "cycles": [],
            },
            "events": [[0, 2, True]],
        }
        stats = c.plan(r, 5, "bank", "conv")
        self.assertEqual(
            stats, {"steps": 2, "branches": 1, "switches": 1, "evaluated": 6}
        )
        self.assertRaises(ValueError, c.plan, r, 5, "first", "conv")
        self.assertRaises(ValueError, c.plan, r, 5, "chain", "conv")
        for events in (
            [[0, 1, True]],
            [[1, 1, True]],
            [[0, 2, 0]],
            [[0, 2, True], [0, 2, True]],
            [[2, 1, False]],
        ):
            self.assertRaises(
                ValueError, c.plan, r | {"events": events}, 5, "snapshot", "conv"
            )

    def test_plans(self):
        x = {
            "widths": [3, 4, 5],
            "joint_ple": 3,
            "early_grams": 0,
            "stream_retries": [False] * 3,
            "buffered": [False] * 3,
            "draft_graphs": 23,
        }

        def pair(v):
            return {"snapshot": v, "bank": v | {"buffered": [True] * 3}}

        c.verify_capture(pair(x), "w3-shared")
        y = x | {"early_grams": 3, "stream_retries": [False, True, False]}
        c.verify_capture(pair(y), "bf16")
        self.assertRaises(
            ValueError, c.verify_capture, {"snapshot": x, "bank": x}, "w3-shared"
        )
        self.assertRaises(ValueError, c.verify_capture, pair(x), "bf16")
        self.assertRaises(ValueError, c.verify_capture, pair(y), "w3-shared")
        for flags in ([False], [0] * 3, [None] * 3):
            self.assertRaises(
                ValueError,
                c.verify_capture,
                pair(y | {"stream_retries": flags}),
                "bf16",
            )
        self.assertRaises(
            ValueError,
            c.verify_capture,
            pair(x | {"stream_retries": [True] * 3}),
            "w3-shared",
        )

    def test_change(self):
        if not (c.ROOT / "summary.json").is_file():
            self.skipTest("Collect the per-policy data first")
        for mode in c.MODES:
            original = c.ev.read(c.ROOT / (mode + ".json"))
            c.audit(original, c.ROOT.parent, mode, False)
            for key in ("modules", "proof", "timings", "minimum", "stems", "capture"):
                d = deepcopy(original)
                d[key] = [] if key == "timings" else {}
                d["verified"] = c.ev.fingerprint(
                    {k: v for k, v in d.items() if k != "verified"}
                )
                self.assertRaises(ValueError, c.audit, d, c.ROOT.parent, mode, False)


if __name__ == "__main__":
    unittest.main()
