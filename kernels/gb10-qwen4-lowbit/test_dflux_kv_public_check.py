"""Check that bounds cannot change a proposal, score or graph set."""

import unittest
from copy import deepcopy

import dflux_kv_public_check as kv
from test_dflux_cost_check import records


class Test(unittest.TestCase):
    def setUp(self):
        d, self.base = records()
        self.data = d
        for i, r in enumerate(d["runs"]):
            key = r["arm"]
            r["draft_bytes"] = d["runs"][0]["draft_bytes"]
            r["policy"] = kv.policy(key)
            r["graphs"] = list(kv.GRAPHS[key])
            r["captures"] = len(r["graphs"])
            r["windows"] = r["captures"] if key != "A" else 0
            if i < 3:
                r["confidence"] = [[1, "a" * 64] for _ in range(24)]

    def test_comparison(self):
        kv.cost.receipts(self.data, self.base, kv=kv)
        kv.match(self.data["runs"])
        for name, x in (
            ("windows", 1),
            ("graphs", [1]),
            ("captures", 1),
            ("draft_bytes", 100),
            ("confidence", [[1, "b" * 64]] * 24),
            ("confidence", [[2, "a" * 64]] * 24),
            ("free", ["cd"] * 24),
            ("guesses", "b" * 64),
            ("policy", kv.policy("A")),
        ):
            d = deepcopy(self.data)
            d["runs"][2][name] = x
            with self.subTest(changed=name), self.assertRaises(ValueError):
                kv.cost.receipts(d, self.base, kv=kv)
                kv.match(d["runs"])


if __name__ == "__main__":
    unittest.main()
