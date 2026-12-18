"""Offline tests for launch identity, matched samples and timing arithmetic."""

import itertools
import unittest
from copy import deepcopy

import panel_fit_check as check
from test_survivor_check import synthetic


def panel():
    rows = synthetic()
    for row in rows:
        mode, bits, *_ = row["sample"]
        if mode == "ple":
            continue
        row["times"] = [
            {
                "arm": t,
                "result": row["result"],
                "calls": check.launches(mode, bits, t),
                "ns": {"A": 1000, "B": 500, "C": 800, "D": 250}[t],
            }
            for t in check.ORDER
        ]
    return [r for r in rows if r["sample"][0] != "ple"]


class Panel(unittest.TestCase):
    def test_unsigned_checks(self):
        data = {
            "calls": {"survivor_cyc3": 24},
            "panel_load": {"panel_fit3": 24, "panel_rank3": 4},
            "panel_prepare": {"panel_fit3": 40, "panel_rank3": 4},
            "panel_calls": {"panel_fit3": 40, "panel_rank3": 4},
        }
        check.model_launches(data, stages=True)
        for k, value in data.items():
            for key in value:
                bad = deepcopy(data)
                bad[k][key] += 1
                with self.assertRaises(ValueError):
                    check.model_launches(bad, stages=True)
        with self.assertRaises(ValueError):
            check.model_launches(data, stages=False)
        check.model_launches(
            {k: data[k] for k in ("calls", "panel_calls")}, stages=False
        )

    def test_order(self):
        groups = [check.ORDER[i : i + 4] for i in range(0, 16, 4)]
        for seq in groups + list(zip(*groups, strict=True)):
            self.assertEqual("".join(sorted(seq)), "ABCD")
        self.assertEqual(
            len({(x, y) for g in groups for x, y in itertools.pairwise(g)}), 12
        )

    def test_speeds(self):
        rows = panel()
        data = check.paired(rows)
        self.assertEqual(set(data), {"cyc2", "cyc3", "exp2", "exp3"})
        for v in data.values():
            self.assertEqual(v["count"], 8)
            self.assertEqual(v["speedup"]["AD"], 4)
            self.assertEqual(v["wins"]["AB"], 8)
            self.assertEqual(v["omit_layer_ad"], [4] * 4)
        check.same_samples(rows, {"samples": synthetic()})
        for field in ("source", "result", "sample"):
            bad = deepcopy(rows)
            bad[2][field] = None
            with self.assertRaises(ValueError):
                check.same_samples(bad, {"samples": synthetic()})

    def test_faults(self):
        for k, v in (("arm", "D"), ("ns", -1), ("result", "0" * 64), ("calls", {})):
            rows = panel()
            rows[1]["times"][1][k] = v
            with self.assertRaises(ValueError):
                check.paired(rows)
        with self.assertRaises(ValueError):
            check.paired(panel()[:-1])
        rows = panel()
        rows[0]["times"][3]["calls"]["panel_rank2"] = 3
        with self.assertRaises(ValueError):
            check.paired(rows)
        rows = panel()
        rows[0]["times"].pop()
        with self.assertRaises(ValueError):
            check.paired(rows)


if __name__ == "__main__":
    unittest.main()
