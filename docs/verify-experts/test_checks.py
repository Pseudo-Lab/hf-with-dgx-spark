import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check


class Trace(unittest.TestCase):
    def test_grid(self):
        d = check.ev.read(check.OUT / "bf16-wide.json")["profile"]

        def case(x):
            return check.breakdown("bf16", "wide", x)

        self.assertEqual(case(d)["schedule_calls"], 640)
        for field in ("calls", "kernel_ns"):
            with self.assertRaisesRegex(ValueError, "sums"):
                case(d | {field: 1})
        with self.assertRaisesRegex(ValueError, "schedule"):
            check.breakdown("bf16", "jobs", d)
        for slot in ("8192", "4096"):
            row = copy.deepcopy(d)
            row["grid_x"]["gather_tiles"][slot][0] += 1
            with self.assertRaisesRegex(ValueError, "grid"):
                case(row)
        row = copy.deepcopy(d)
        row["by_name"]["compact_wide"][1] = -1
        self.assertRaisesRegex(ValueError, "event", case, row)
        other = check.ev.read(check.OUT / "w3-shared-jobs.json")["profile"]
        with self.assertRaisesRegex(ValueError, "gather"):
            check.breakdown("w3-shared", "jobs", other | {"grid_x": d["grid_x"]})


if __name__ == "__main__":
    unittest.main()
