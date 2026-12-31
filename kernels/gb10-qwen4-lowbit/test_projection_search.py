"""Fault-injection tests for grid completeness, selections and model estimates."""

import unittest
from copy import deepcopy

import projection_search as p


class TestProjectionSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans, cls.data = p.read(p.OUT, False)

    def test_coverage(self):
        scores = p.summarize(self.data, self.plans, p.OUT.parent)
        ex = scores["expert"]
        self.assertEqual(ex["launches"], 792)
        self.assertEqual(len(ex["groups"]), 4)
        att = scores["attention"]
        self.assertEqual(att["fit_cases"], 687)
        self.assertEqual(len(att["plan"]), 8)
        self.assertEqual(len({v[0] for v in att["plan"].values()}), 6)
        self.assertEqual(att["estimated"]["calls"], 71_200)
        self.assertEqual(att["estimated"]["changed"], 42_320)
        self.assertTrue(
            all(r["calls"] == 0 for k, r in att["rows"].items() if k.endswith("-1"))
        )

    def test_grid_and_allocation(self):
        raw = deepcopy(self.data["expert"])
        del raw["5-up-8-near"]["2-4"]
        with self.assertRaisesRegex(ValueError, "grid"):
            p.expert(raw, self.data["sizes"], self.plans["expert"])
        for name in ("old", "new", "literal_lanes"):
            case = dict(self.data["sizes"]["31-down"])
            case[name] += 1
            with self.assertRaisesRegex(ValueError, "resident"):
                p.storage(case, p.SIZES["down"])

    def test_disjoint_layers(self):
        d = deepcopy(self.data["attention"])
        d["test"]["out"][0] = 0
        with self.assertRaisesRegex(ValueError, "layers"):
            p.check_weights(d)
        d["test"] = p.TEST
        d["weights"].popitem()
        with self.assertRaisesRegex(ValueError, "weights"):
            p.check_weights(d)

    def test_choice_locked_before_holdout(self):
        d = deepcopy(self.data["attention"])
        d["choices"]["out-6"] = "base"
        with self.assertRaisesRegex(ValueError, "after testing"):
            p.decide(d, self.plans["attention"], "out", 6)
        d["choices"] = self.data["attention"]["choices"]
        d["holdout"]["out-6"]["base"]["regs"] += 1
        with self.assertRaisesRegex(ValueError, "attributes"):
            p.decide(d, self.plans["attention"], "out", 6)

    def test_times_and_missing_events(self):
        for v in [True, 0, -3, float("inf"), float("nan"), "1"]:
            d = deepcopy(self.data["attention"])
            times = d["fit"]["qkv-2"]["base"]["us"]
            times[0] = v
            with self.assertRaisesRegex(ValueError, "event"):
                p.decide(d, self.plans["attention"], "qkv", 2)
        times.pop(0)
        with self.assertRaisesRegex(ValueError, "event"):
            p.decide(d, self.plans["attention"], "qkv", 2)

    def test_pairing_threshold(self):
        d = deepcopy(self.data["attention"])
        opt = d["choices"]["out-6"]
        held = d["holdout"]["out-6"]
        held["base"]["us"] = [10.0] * 25
        for wins in (16, 17):
            held[opt]["us"] = [9.0] * wins + [11.0] * (25 - wins)
            row = p.decide(d, self.plans["attention"], "out", 6)
            self.assertEqual(row["wins"], wins)
            self.assertEqual(row["keep"], wins == 17)
        fit = d["fit"]["out-6"]
        fit["base"]["us"] = [1.024 * p.median(fit[opt]["us"])] * 9
        self.assertFalse(p.decide(d, self.plans["attention"], "out", 6)["keep"])


if __name__ == "__main__":
    unittest.main()
