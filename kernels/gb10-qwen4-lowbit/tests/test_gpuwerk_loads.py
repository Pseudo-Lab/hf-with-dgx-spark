"""Check accounting, rounding, identity, and ordering of public GB10 measurements."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpuwerk_loads as study


class TestSeries(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads((study.OUT / "observations.json").read_text())["values"]

    def test_complete(self):
        t = study.inspect(study.OUT)
        mtp = t["vllm-qwen4-fp8-mtp3"]["32"]
        self.assertEqual(
            (len(t), mtp["runs"], mtp["requests"], mtp["tokens"]), (13, 2, 128, 65536)
        )
        self.assertAlmostEqual(mtp["mean_rate"], 261.8)
        self.assertAlmostEqual(mtp["pooled_rate"], 65536 / (124.87 + 125.44))
        self.assertNotIn("32", t["vllm-qwen4-fp8-mtp3-nothink"])

    def test_rounding(self):
        # Separately rounded time and rate can legitimately differ by > 0.05.
        d = self.rows["lcpp-qwen4-gsq-iq3-xxs-mtp"]
        self.assertTrue(any(abs(r[6] / 10 - 100 * r[4] / r[5]) > 0.06 for r in d))
        study.audit(self.rows)
        d[4][6] += 3
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            study.audit(self.rows, pinned=False)

    def test_invalid_record(self):
        for idx, value in enumerate([1, False, 12, 1, 33000, 0, 1, 0, 0]):
            with self.subTest(index=idx):
                bad = deepcopy(self.rows)
                bad["vllm-qwen4-fp8"][-1][idx] = value
                with self.assertRaises(ValueError):
                    study.audit(bad, pinned=False)

    def test_missing_and_duplicate(self):
        for name in list(self.rows):
            bad = deepcopy(self.rows)
            del bad[name]
            with self.assertRaisesRegex(ValueError, "Missing model"):
                study.audit(bad, pinned=False)
        rows = self.rows["lcpp-qwen4-q4"]
        rows[1] = rows[0]
        with self.assertRaisesRegex(ValueError, "schedule"):
            study.audit(self.rows, pinned=False)

    def test_pin(self):
        self.rows["lcpp-qwen4-q4"][2][-1] += 1
        with self.assertRaisesRegex(ValueError, "numeric observations"):
            study.audit(self.rows)


if __name__ == "__main__":
    unittest.main()
