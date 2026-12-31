"""Tests for public prompt score, accounting, comparison and timing."""

import json
import unittest
from collections import Counter

import basalt_speed_check as check
from basalt_fixtures import CASES, PROMPTS, structured


def object_for(i):
    return {
        "id": i,
        "name": f"item_{i}",
        "category": ("alpha", "beta", "gamma", "delta")[(i - 1) % 4],
        "value": 7 * i,
        "active": i % 2 == 0,
        "tags": ["t1", "t2"],
    }


class TestComparison(unittest.TestCase):
    def test_grammar(self):
        items = [object_for(i) for i in range(1, 201)]
        good = json.dumps(items)
        self.assertTrue(structured(good)["complete"])
        self.assertEqual(
            structured(good[:-11]),
            {"objects": 199, "matching": 199, "closed": False, "complete": False},
        )
        items[3]["active"] = 1
        items[0]["id"] = True
        items[5] = dict(reversed(list(items[5].items())))
        items[8]["tags"].reverse()
        score = structured(json.dumps(items))
        self.assertEqual(
            score, {"objects": 200, "matching": 196, "closed": True, "complete": False}
        )
        self.assertFalse(structured(good + " trailing")["closed"])
        self.assertFalse(structured(good[:-1] + ",]")["closed"])
        self.assertEqual(structured('[{"a":1,"a":1}]')["matching"], 0)
        self.assertEqual(structured("oops")["objects"], 0)
        with self.assertRaises(ValueError):
            check.structure(score | {"complete": True})

    def test_replay(self):
        self.assertEqual(check.order(True), [("scalar", k) for k in CASES])
        runs = check.order(False)
        self.assertEqual(len(runs), 36)
        counts = Counter(runs)
        for name in check.MTP:
            for k in CASES:
                self.assertEqual(counts[name, k], 3 if k in PROMPTS else 1)
        first = [runs[i][0] for i in (0, 12, 24)]
        self.assertEqual(first, list(check.MTP))

    def test_commit(self):
        row = {
            "history": "a" * 64,
            "widths": {"128": [2, 199], "8": [1, 5]},
            "periodic": 2,
        }
        self.assertEqual(check.events(row, "periodic128", 205), 3)
        self.assertEqual(check.events(row, "periodic128", 206), 3)
        for name, n in (
            ("series128", 205),
            ("series16", 205),
            ("scalar", 205),
            ("periodic128", 207),
            ("periodic128", 204),
        ):
            with self.assertRaises(ValueError):
                check.events(row, name, n)
        with self.assertRaises(ValueError):
            check.events(row | {"periodic": 3}, "periodic128", 205)
        with self.assertRaises(ValueError):
            check.events(
                row | {"periodic": 0, "widths": {"32": [2, 65]}}, "series128", 66
            )

    def test_timer(self):
        stamps = {"first_ns": 10**9, "last_ns": 2 * 10**9, "total_ns": 3 * 10**9}
        sample = check.rates(stamps, 101, "pp1")
        self.assertEqual(sample["decode_tps"], 50)
        self.assertEqual(sample["to_first_tps"], 16676)
        self.assertEqual(sample["wall_tps"], 101 / 3)
        with self.assertRaises(ValueError):
            check.rates(stamps | {"last_ns": 4 * 10**9}, 101, "pp1")


if __name__ == "__main__":
    unittest.main()
