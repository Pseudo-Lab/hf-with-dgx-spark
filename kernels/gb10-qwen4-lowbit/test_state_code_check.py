"""Refuse under-filled batches, skipped launches, stale cache and partial timings."""

import unittest
from copy import deepcopy

import state_code_check as c


class Checks(unittest.TestCase):
    def test_policy(self):
        a = {
            "policy": "p4w16",
            "delta_grid": {"batch_delta16": 30},
            "extra_bytes": 23961604,
            "setup_ns": 4,
        }
        c.setup(a, "p4w16")
        c.setup(dict(a, policy="triton", delta_grid={}, extra_bytes=0), "triton")
        for key, value in [
            ("policy", "p3w16"),
            ("delta_grid", {"batch_delta16": 29}),
            ("extra_bytes", 0),
            ("setup_ns", True),
        ]:
            with self.assertRaises(ValueError):
                c.setup({**a, key: value}, "p4w16")

    def test_match(self):
        gold = [
            {"tokens": 2, "cache": "state", "output": "ID", "logits": "raw"}
            for _ in range(8)
        ]
        record = {"results": deepcopy(gold), "schedule": [[j, 0, 1] for j in range(8)]}
        c.proof(record, gold)
        for key in ("logits", "output", "cache"):
            alt = deepcopy(record)
            alt["results"][3][key] = "other"
            with self.assertRaises(ValueError):
                c.proof(alt, gold)
        record["schedule"][1][2] = 2
        with self.assertRaises(ValueError):
            c.proof(record, gold)

    def test_timing(self):
        gold = [[{"tokens": 2, "output": i} for i in range(8)] for _ in range(3)]
        events = [
            {
                "slot": i,
                "first_step": 0,
                "last_step": 1,
                "start_ns": 0,
                "first_ns": 10,
                "last_ns": 17,
                "tokens": 2,
                "output": i,
            }
            for i in range(8)
        ]
        runs = [
            {
                "policy": tag,
                "waves": [
                    {"ns": s, "steps": 1, "events": deepcopy(events)} for _ in range(3)
                ],
            }
            for tag, s in zip(c.ORDER, [40, 20, 30, 90], strict=True)
        ]
        out = c.timings(runs, gold)
        self.assertEqual(out["pairs"], [2, 3])
        self.assertEqual(out["speedup"], 2.6)
        self.assertEqual(out["logits"], 48 * 248320)
        for a in (runs[:-1], runs[1:] + runs[:1]):
            with self.assertRaises(ValueError):
                c.timings(a, gold)
        bad = deepcopy(runs)
        bad[0]["waves"].pop()
        with self.assertRaises(ValueError):
            c.timings(bad, gold)
        runs[1]["waves"][1]["events"][5]["output"] = 6
        with self.assertRaises(ValueError):
            c.timings(runs, gold)


if __name__ == "__main__":
    unittest.main()
