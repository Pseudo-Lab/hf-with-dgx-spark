"""Validate the maintenance brief and its exact source identities without CUDA."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import handoff
import tasks


class Briefs(unittest.TestCase):
    def test_snapshot_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshots = []
            for n in [1, 3]:
                base = root / "bf16/stock" / f"r{n}"
                (base / "browser").mkdir(parents=True)
                raw = f"<!doctype html><p>stock {n}</p></html>".encode()
                (base / "response.txt").write_bytes(raw)
                (base / "browser/product.html.txt").write_bytes(raw)
                snapshots.append(tasks.digest(raw))
            with patch.dict(handoff.INPUTS, {"stock": snapshots}):
                prompt = handoff.prompt(root, "stock")
                self.assertEqual(prompt.count(tasks.COMMON.strip()), 1)
                self.assertLess(prompt.index("stock 1"), prompt.index("stock 3"))
                self.assertTrue(prompt.endswith(tasks.DELIVER))
                (base / "response.txt").write_bytes(raw + b" ")
                with self.assertRaises(ValueError):
                    handoff.prompt(root, "stock")

    def test_same_file_for_every_engine(self):
        with patch.object(handoff, "original", return_value=("first", "current")):
            for case in tasks.CASES:
                s = handoff.prompt(None, case)
                self.assertIn(handoff.SPEC[case], s)
                self.assertIn(tasks.CHANGES[case], s)
                self.assertNotIn("GB10 원본", s)
                self.assertNotIn("KREW", s)
                for arm in handoff.ARMS:
                    self.assertNotIn(arm, s)


if __name__ == "__main__":
    unittest.main()
