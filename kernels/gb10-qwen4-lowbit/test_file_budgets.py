"""Test sub-4-bit accounting independently of the Hub."""

import unittest
from copy import deepcopy

import file_budgets as fb


class Files(unittest.TestCase):
    def test_snapshots(self):
        repos = fb.ev.read(fb.OUT / "snapshots.json")
        data = fb.report(repos)
        self.assertEqual(len(data["files"]), 6)
        for field in ("bytes", "above_3bit_bytes", "above_4bit_bytes"):
            rows = data["files"]
            self.assertEqual(
                rows["GetAwen/VQ64+residual"][field] - rows["GetAwen/VQ64"][field],
                2_013_282_304,
            )
        self.assertLess(data["weights"]["trellis-fit3"]["above_3bit_bytes"], 0)
        self.assertGreater(rows["GetAwen/VQ64"]["above_3bit_bytes"], 0)
        self.assertLess(rows["Basalt/STQ-2.750"]["above_4bit_bytes"], 0)
        self.assertGreater(rows["Basalt/STQ-3.000"]["above_4bit_bytes"], 0)
        for changed in (repos[:-1], repos + repos[:1], list(reversed(repos))):
            with self.assertRaises(ValueError):
                fb.report(changed)
        for i, val in enumerate(("other.gguf", False, "a" * 64)):
            changed = deepcopy(repos)
            changed[0]["files"][0][i] = val
            with self.assertRaises(ValueError):
                fb.report(changed)

    def test_boundaries(self):
        for width in (2, 3, 4):
            size = 55_964_637_040 * width // 8
            self.assertEqual(fb.row(size)["equivalent_bits"], width)
            self.assertGreater(fb.row(size + 1)["equivalent_bits"], width)
        for size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                fb.row(size)


if __name__ == "__main__":
    unittest.main()
