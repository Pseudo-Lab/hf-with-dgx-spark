"""Keep width and vocabulary decisions separate in the paired experiment."""

import unittest
from copy import deepcopy

import dflux_cost_check as c


def records():
    codes = ["ff"] * 24
    free = ["01"] * 24
    ref = {
        "arm": "B",
        "policy": c.panel.policy("B"),
        "recheck": True,
        "timed": [{"code": k} for k in codes],
        "captures": 8,
        "blocks": [4] * 20,
        "prefill_bytes": 10,
        "peak": 800000000,
        "setup_ns": 1,
        "draft_bytes": 576754688,
        "proof": "aa",
        "short": "bb",
        "schedule": c.ev.fingerprint(codes),
    }
    runs = []
    for i, k in enumerate(c.ORDER):
        row = {**deepcopy(ref), "arm": k, "policy": c.policy(k), "recheck": i < 3}
        if k == "C":
            row["draft_bytes"] = 576754688 - 71516160 + 72480 * 296
        if i < 3:
            row.update(guesses="f" * 64, free=list(free))
        runs.append(row)
    return {"runs": runs}, {"runs": [ref], "guesses": "f" * 64, "free": free}


class Test(unittest.TestCase):
    def test_cases(self):
        d, base = records()
        self.assertEqual(set(c.receipts(d, base)), set("ABC"))
        self.assertEqual(c.policy("A")["cost"], 8)
        self.assertEqual(c.policy("B")["cost"], 4)
        self.assertIsNone(c.policy("B")["ko_prefix"])
        self.assertEqual(c.policy("C")["ko_prefix"], 65536)

    def test_order_and_repeats(self):
        for i, change in (
            (0, {"guesses": "c" * 64}),
            (1, {"policy": c.policy("C")}),
            (2, {"draft_bytes": 576754688}),
            (3, {"captures": 0}),
            (4, {"schedule": "e" * 64}),
            (5, {"recheck": True}),
        ):
            d, base = records()
            d["runs"][i].update(change)
            with self.assertRaises(ValueError):
                c.receipts(d, base)


if __name__ == "__main__":
    unittest.main()
