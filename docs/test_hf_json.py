"""Regression tests for the structured-output attribution."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_json as layout


class Checks(unittest.TestCase):
    def test_accounting(self):
        data = layout.summarize(layout.ev.OUT.parent)
        a, b = data["profiles"].values()
        self.assertEqual((a["tokens"], b["tokens"]), (7630, 7230))
        self.assertEqual((a["newlines"], b["newlines"]), (201, 0))
        self.assertEqual(data["extra_boundary_tokens"], 199)
        self.assertEqual(
            [
                a["parts"][k] - b["parts"][k]
                for k in ("head", "fields", "between", "tail", "end")
            ],
            [1, 0, 398, 1, 0],
        )
        self.assertEqual(a["ascii_bytes"] - b["ascii_bytes"], 201)
        self.assertEqual(a["canonical_sha256"], b["canonical_sha256"])
        self.assertGreater(b["objects_s"]["wide"], a["objects_s"]["wide"])

    def test_wrong_target_or_eos(self):
        ref = layout.wide.anchor(layout.ev.OUT.parent, "bf16")["proof"]["struct"]
        for mode, row in (
            ("w3-shared", ref),
            ("bf16", ref | {"eos": False}),
            ("bf16", ref | {"tokens": 7629}),
            ("bf16", ref | {"output": "a" * 64}),
            ("bf16", ref | {"structured": {}}),
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                layout.reconstruct(mode, row)


if __name__ == "__main__":
    unittest.main()
