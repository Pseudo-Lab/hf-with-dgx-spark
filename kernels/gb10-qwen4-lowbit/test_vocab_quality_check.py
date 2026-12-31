"""Exercise the storage ledger, the control identity and paired quality estimates."""

import copy
import unittest

import vocab_quality_check as check


class HeadQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control = check.ev.read(check.base.FOLDER / "channel4.json")["scores"]

    def test_budget(self):
        self.assertEqual(
            check.head_bytes(),
            {
                "w4": 318246912,
                "norm4": 318246912,
                "int8": 516505600,
                "bf16": 1017118720,
            },
        )
        p = check.payload("channel4")
        self.assertEqual(p["int8"]["bytes"], 27942137592)
        self.assertEqual(p["norm4"], p["w4"])
        self.assertLess(p["int8"]["bpw"], 4.0)
        self.assertGreater(p["bf16"]["bpw"], 4.0)
        self.assertLess(p["int8"]["text_bpw"], p["int8"]["bpw"])

    def synth(self):
        return {
            m: [
                r | {"bf16": check.ev.fingerprint([m, i])}
                for i, r in enumerate(self.control)
            ]
            if m != "w4"
            else copy.deepcopy(self.control)
            for m in check.MODES
        }

    def test_scores(self):
        rows = self.synth()
        check.verify_scores(rows, "channel4", self.control)
        for key in ("top1", "bf16", "answers", "reference_nll"):
            broken = self.synth()
            broken["w4"][1][key] = None
            with self.assertRaises(ValueError):
                check.verify_scores(broken, "channel4", self.control)
        rows["norm4"][0]["bf16"] = rows["int8"][0]["bf16"]
        with self.assertRaises(ValueError):
            check.verify_scores(rows, "channel4", self.control)

    def test_deltas(self):
        d = {
            "scores": {k: self.control[:3] for k in check.MODES},
            "disk": check.payload("channel4"),
        }
        for mode, row in check.compare(d).items():
            self.assertEqual(len(row["delta"]), 0 if mode == "w4" else 4)
            for v in row["delta"].values():
                self.assertEqual(v, {"point": 0.0, "interval": [0.0, 0.0]})

    def test_inputs(self):
        dense = {k: check.ev.fingerprint(k) for k in check.MODES} | {
            "bf16": check.ORIGINAL[check.HEAD]
        }
        p = {
            "dense": dense,
            "error": {
                m: [0.0, 0.0] if m == "bf16" else [0.2, 0.1] for m in check.MODES
            },
            "importance": check.ev.fingerprint("fixture"),
            "inputs": check.ORIGINAL,
            "bytes": check.head_bytes(),
        }
        check.projection(p)
        for k, val in (
            ("importance", "x"),
            ("bytes", {}),
            ("error", {}),
            ("inputs", {}),
            ("dense", dense | {"w4": dense["norm4"]}),
        ):
            with self.assertRaises(ValueError):
                check.projection(p | {k: val})


if __name__ == "__main__":
    unittest.main()
