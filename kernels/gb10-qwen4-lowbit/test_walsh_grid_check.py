"""Mutate the mask fitter, bit stream, storage and product references."""

import copy
import os
import unittest
from pathlib import Path

import evidence as ev
import walsh_grid_check as check


class Grid(unittest.TestCase):
    def test_grid(self):
        top = Path(os.environ.get("WALSH_GRID_INPUTS", ev.OUT.parent))
        refs = check.references(top, git=False)
        src = top / "walsh-grid"
        fit = ev.read(src / "fit.json")
        d = ev.read(src / "gpu.json")
        self.assertEqual(
            check.audit(fit, refs, git=False), ev.read(src / "summary.json")
        )
        check.gpu(d, fit, git=False)
        old = refs[-1]["sets"]["walsh1283"]
        item = fit["sets"]["3"]
        for change, why in (
            ({"winner": "full"}, "selection"),
            ({"step": 96}, "selection"),
            ({"last": item["third"]}, "weights"),
        ):
            with self.assertRaisesRegex(ValueError, why):
                check.case("3", item | change, old)
        broken = copy.deepcopy(d)
        broken["sets"]["2"]["third"]["words"] = "1" * 64
        broken.pop("verified")
        broken["verified"] = ev.fingerprint(broken)
        with self.assertRaisesRegex(ValueError, "assignment"):
            check.gpu(broken, fit, git=False)
        for key, value in (
            ("bytes", 0),
            ("table", 0),
            ("result", "a" * 64),
            ("packed", "a" * 64),
        ):
            row = copy.deepcopy(d["sets"]["2"]["last"]["projection"])
            row["down"]["paths"]["stream"][key] = value
            with self.assertRaisesRegex(ValueError, "Different"):
                check.projections(row, "2")


if __name__ == "__main__":
    unittest.main()
