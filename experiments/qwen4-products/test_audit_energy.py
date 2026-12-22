"""A single bad output, timestamp, counter or aggregation invalidates an energy comparison."""

import copy
import unittest

import audit_energy as audit
import energy_plan as plan


class Checks(unittest.TestCase):
    def trial(self):
        data = {
            "input_ids": [100, 99, 3],
            "output_ids": [2, 1],
            "cache": {"k": "old"},
            "response": "text",
        }
        src = {"source": "id", "data": data, "traces": {}}
        sample = {
            "pre": [[1, 2, 0], [3, 4, 100]],
            "post": [
                [1_000_000_008, 1_000_000_009, 2100],
                [1_100_000_010, 1_100_000_011, 2220],
            ],
            "begin_ns": 7,
            "end_ns": 1_000_000_007,
        }
        item = {
            "case": "bench",
            "rule": "original",
            "source": "id",
            "timing": {"total_ns": 990_000_000, "first_ns": 3, "last_ns": 989_000_000},
            "window": sample,
            "temperature": [61, 62],
            "tokens": 2,
            "input": plan.digest(data["input_ids"]),
            "output": plan.digest(data["output_ids"]),
            "response": "text",
            "cache": plan.digest(data["cache"]),
            "trace": None,
            "diff": [],
        }
        return item, src

    def test_changed_response_rejected(self):
        trial, source = self.trial()
        row = audit.request("bf16", trial, source, 1, 1)
        self.assertEqual((row["mj"], row["next_mj"], row["tokens"]), (2000, 2120, 2))
        for key in (
            "response",
            "output",
            "input",
            "cache",
            "trace",
            "diff",
            "tokens",
            "source",
        ):
            other = copy.deepcopy(trial)
            other[key] = "different"
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.request("bf16", other, source, 1, 1)

    def test_cross_window_overlap(self):
        trial, source = self.trial()
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            audit.follow(trial["window"], (3, 0))
        with self.assertRaisesRegex(ValueError, "counter"):
            audit.follow(trial["window"], (0, 30))
        self.assertEqual(audit.follow(trial["window"], (0, 0)), (1100000011, 2220))
        trial["timing"]["total_ns"] = 1_000_000_001
        with self.assertRaisesRegex(ValueError, "duration"):
            audit.request("bf16", trial, source, 1, 1)

    def test_count_the_three_apps_once(self):
        trial, s = self.trial()
        rows = []
        for i, (app, rule) in enumerate(plan.order("bf16")):
            trial["case"] = app
            rows.append(audit.request("bf16", trial, s, i + 1, 1 + i // 3))
        d = audit.total(rows)
        self.assertEqual(d["round_mj"], [6000, 6000])
        self.assertEqual(d["round_mj_next"], [6360, 6360])
        self.assertEqual(d["tokens"], 12)
        self.assertEqual(d["mj"], 12000)
        self.assertEqual(d["average_w"], 2.0)
        self.assertEqual(d["joules_per_k"], 1000.0)
        rows[-1]["case"] = "stock"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.total(rows)


if __name__ == "__main__":
    unittest.main()
