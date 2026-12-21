"""Confirm layout controls, bit comparisons and the pinned SM 12.1 witness."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check as run


class Results(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(run.RECORD.read_text())
        self.item = self.data["runs"][0]

    def reject(self, message):
        self.data["verified"] = run.digest(self.data)
        with self.assertRaisesRegex(ValueError, message):
            run.validate(self.data, recorded=True)

    def test_exact_and_observed(self):
        rows = run.validate(self.data, recorded=True)
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({tuple(r[:3]) for r in rows}), 96)
        for _, _, _, a, b, c in run.cases():
            self.assertEqual(len(b), 128)
            for i in range(16):
                self.assertEqual(sum(a[i * 16 : i * 16 + 16]), 0)
            self.assertEqual(len(set(c)), 1)
        self.assertEqual(
            [len(t) for t in run.inputs()], [99 * n for n in (256, 128, 128)]
        )
        self.assertEqual(run.digest(self.data), PINNED)

    def test_repeat_build(self):
        self.data["runs"].append(deepcopy(self.item))
        self.reject("Duplicate")

    def test_layout(self):
        self.item["output"]["two8"]["control"][1][90] = "80000000"
        self.reject("integer products")

    def test_source(self):
        self.data["sources"]["device.rs"] = "a" * 64
        self.reject("sources")

    def test_missing_shape(self):
        self.data["runs"][2]["instructions"] = [2, 1]
        self.reject("HMMA")

    def test_inconsistent(self):
        self.item["output"]["one16"]["result"][0] = "40000000"
        self.reject("disagree")

    def test_short(self):
        self.item["output"]["two8"]["result"].pop()
        self.reject("Missing")

    def test_nonfinite(self):
        self.item["output"]["swap16"]["result"][14] = "ffc10000"
        self.reject("nonfinite")

    def test_witness(self):
        for item in self.data["runs"]:
            for name in ("one16", "swap16"):
                item["output"][name] = deepcopy(item["output"]["two8"])
        self.reject("Counterexample")


PINNED = "c2d7aee96ec82b497f90534fe3bd3601f0f2e7e24895df6f42b09bc917bccdf9"

if __name__ == "__main__":
    unittest.main()
