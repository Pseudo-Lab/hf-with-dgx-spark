"""Catch missing positions, unequal workloads, timing cuts and mixed policies."""

import copy
import unittest

import cycle_startup_check as check


def sample(i):
    rows = []
    name = check.ORDER[i]
    for j, w in enumerate(check.WIDTHS):
        rows.append(
            {
                "width": w,
                "commits": w,
                "reference_steps": w if name == "reuse" else (256 if j == 0 else 0),
                "snapshot_bytes": w * check.ev.V * 2 + 2**26,
                "prefix_sum": w * (w + 1) // 2,
                "forwards": 3,
            }
        )
    return {
        "graphs": rows,
        "index": i,
        "policy": name,
        "elapsed_ns": 100,
        "times_ns": [1] * (12 if name == "reuse" else 1),
        "checks": 1728 if name == "device" else 0,
        "logit_bytes": 84341391360 if name == "device" else 0,
    }


class Startup(unittest.TestCase):
    def test_order(self):
        self.assertEqual(
            check.ORDER, ("reuse", "share", "device", "device", "share", "reuse")
        )
        for i, name in enumerate(check.ORDER):
            value = sample(i)
            stats = check.details(value, i)
            self.assertEqual(stats["reference_steps"], 1728 if name == "reuse" else 256)
            for key, bad in (
                ("times_ns", [100]),
                ("index", True),
                ("policy", "all"),
                ("checks", 1),
                ("logit_bytes", 1),
                ("elapsed_ns", -1),
                ("graphs", value["graphs"][:-1]),
            ):
                with self.assertRaises(ValueError):
                    check.details(value | {key: bad}, i)
            for key in value["graphs"][0]:
                d = copy.deepcopy(value)
                d["graphs"][8][key] += 1
                with self.assertRaises(ValueError):
                    check.details(d, i)


if __name__ == "__main__":
    unittest.main()
