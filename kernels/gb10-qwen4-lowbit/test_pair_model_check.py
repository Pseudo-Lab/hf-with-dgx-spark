"""Reject swapped books, truncated comparisons, and inactive expert paths."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import pair_model_check as check
import test_lane_model_check as mock


def runs(bits):
    rows = []
    for i, tag in enumerate(check.lane.order(bits)):
        d = {
            "mode": tag,
            "bytes": check.size(tag),
            "decode": check.prompt.stamp(check.calls(tag, grouped=False)),
            "prefill": {
                k: check.prompt.stamp(check.calls(tag, grouped=True))
                for k in check.ev.CASES
            },
            "inputs": {k: v[1] for k, v in check.ev.CASES.items()},
            "traces": dict.fromkeys(check.ev.CASES, 1),
            "runs": [1, 2] * check.prompt.REPS,
        }
        if i < 2:
            d.update(
                answers=[{"index": j, "cache": 3} for j in range(450)], validation_ns=3
            )
        rows.append(d)
    return {"passes": rows}


class PairModel(unittest.TestCase):
    def test_sample(self):
        for bits in (2, 3):
            d = mock.example(bits)
            sample = "6" * 64
            fn = check.lane.matrices
            self.assertRaises(ValueError, fn, d, d["matrices"], expected_sample=sample)
            d["sample"] = sample
            out = fn(d, d["matrices"], expected_sample=sample)
            self.assertEqual(out["checked_values"], 32212254720)
            self.assertRaises(ValueError, fn, d, d["matrices"])

    def test_storage(self):
        self.assertEqual(check.size("wide2"), check.size("wide3"))
        for tag, extra in (
            ("packed2", 1024),
            ("packed3", 4096),
            ("wide2", 4096),
            ("wide3", 4096),
        ):
            self.assertEqual(check.size(tag) - check.lane.size(tag), 80 * (extra - 256))
            self.assertEqual(len(check.calls(tag, grouped=True)), 120)
            self.assertEqual(len(check.calls(tag, grouped=False)), 80)
        self.assertRaises(ValueError, check.size, "packed4")

    def test_passes(self):
        with patch.object(check.ev, "trace"), patch.object(check.lane.base, "timing"):
            for bits in (2, 3):
                orig = runs(bits)
                self.assertEqual(len(check.examine(orig, bits)), 450)
                for key, bad in (
                    ("decode", []),
                    ("prefill", {}),
                    ("answers", []),
                    ("bytes", 1),
                    ("traces", {}),
                    ("mode", "scalar"),
                    ("validation_ns", 0),
                    ("runs", []),
                    ("inputs", {}),
                ):
                    d = deepcopy(orig)
                    d["passes"][1][key] = bad
                    self.assertRaises(ValueError, check.examine, d, bits)
                orig["passes"][1]["answers"][-1]["cache"] = 42
                self.assertRaises(ValueError, check.examine, orig, bits)


if __name__ == "__main__":
    unittest.main()
