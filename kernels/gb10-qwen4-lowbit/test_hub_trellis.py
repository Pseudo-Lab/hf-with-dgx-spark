"""Validate the source and byte denominators without network or checkpoint access."""

import copy
import unittest
from unittest.mock import patch

import evidence as ev
import hub_trellis as h


class TestTrellis(unittest.TestCase):
    def setUp(self):
        self.data = ev.read(h.OUT)
        self.repo = next(n for n in self.data["packages"] if n.endswith("Q3T"))

    def test_footprint(self):
        q3 = h.audit(self.data)["Q3T"]
        self.assertEqual(q3[2], q3[0] + q3[1])
        self.assertEqual(q3[3] - q3[2], 23040520192)
        self.assertEqual(q3[4], 1144473230)
        self.assertEqual(q3[-1], q3[3] * 8 / 55964637040)

    def test_mutations(self):
        for key in (
            "files",
            "revision",
            "binding",
            "calibration",
            "table",
            "qwen",
            "data_free",
        ):
            with self.subTest(key=key):
                d = copy.deepcopy(self.data)
                row = d["packages"][self.repo]
                if key == "files":
                    del row["files"]["model-experts-00005-of-00008.safetensors"]
                elif key == "table":
                    row["table"]["file_sha256"] = "a" * 64
                elif key == "binding":
                    d["packages"][h.NGRAM]["offset"] += 1
                elif key == "qwen":
                    d["qwen"][h.OLD] = d["qwen"][h.NEW]
                else:
                    row[key] = False
                # Also exercise the semantic checks independently of the seal.
                with (
                    patch.object(h, "SNAPSHOT", ev.fingerprint(d)),
                    self.assertRaises(ValueError),
                ):
                    h.audit(d)


if __name__ == "__main__":
    unittest.main()
