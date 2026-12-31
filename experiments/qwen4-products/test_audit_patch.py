"""Failure cases for audit clocks, patch acceptance and per-position proofs."""

import copy
import tempfile
import unittest
from pathlib import Path

import audit_patch as a
import patch_plan as p


def paired():
    d = {}
    for arm in p.PROFILES:
        d[arm] = {
            way: {
                "cases": {
                    case: {
                        "input": case + way,
                        "source": case,
                        "prompt": 30,
                        "output": "t",
                        "tokens": 9,
                        "response": "s",
                        "document": None,
                        "error": "opening",
                    }
                    for case in p.CASES
                }
            }
            for way in p.WAYS
        }
    logs = {
        arm: {
            "attempts": [
                {
                    "case": case,
                    "way": way,
                    "audit_ns": 1,
                    "proof": {"logits": case, "output": way, "cache": {"h": "value"}},
                }
                for case, way in p.ORDER
            ]
        }
        for arm in p.PROFILES + p.SCALARS
    }
    return d, logs


class CheckSubmissions(unittest.TestCase):
    def test_changed_score_or_response(self):
        d, logs = paired()
        a.compare(d, logs)
        for k in ("logits", "output", "cache"):
            changed = copy.deepcopy(logs)
            changed["w3-scalar"]["attempts"][2]["proof"][k] = "different"
            with self.assertRaisesRegex(ValueError, "Selection"):
                a.compare(d, changed)
        d["native"]["file"]["cases"]["stock"]["document"] = "new"
        with self.assertRaisesRegex(ValueError, "BF16"):
            a.compare(d, logs)

    def test_every_input_is_matched(self):
        d, logs = paired()
        d["hibana"]["patch"]["cases"]["bench"]["input"] = "other"
        with self.assertRaisesRegex(ValueError, "prompt"):
            a.compare(d, logs)

    def test_rejected_request_charged(self):
        record = {
            "case": "bench",
            "way": "patch",
            "wall_ns": 11,
            "test_ns": 0,
            "evidence": None,
        }
        src = {
            "timing": {"total_ns": 7, "first_ns": 1, "last_ns": 5},
            "outer_ns": 8,
            "raw_ns": 8,
            "apply_ns": 2,
        }
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            verdict = a.browser(folder, record, None, {}, "bench", None)
            self.assertFalse(verdict["accepted"])
            row = {
                **a.clocks(src, record, "bf16"),
                "tokens": 4,
                "prompt": 8,
                "cache_values": 500,
                "quality": verdict,
                "document": None,
            }
            sums = a.totals([row, row])
            self.assertEqual(
                (sums["assembled"], sums["passed"], sums["wall_ns"], sums["model_ns"]),
                (0, 0, 22, 14),
            )
            (folder / "candidate.txt").touch()
            with self.assertRaisesRegex(ValueError, "Invalid submission"):
                a.browser(folder, record, None, {}, "bench", None)
        for key, wrong in (("outer_ns", 6), ("raw_ns", 0), ("apply_ns", 4)):
            with self.assertRaises(ValueError):
                a.clocks({**src, key: wrong}, record, "bf16")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            a.clocks(src, {**record, "test_ns": 8}, "bf16")

    def test_public_source_paths(self):
        a.source_map({"experiments/a.py": "a" * 64}, "", False)
        for bad in ("/nested/path", "kernels/../x", "local/x"):
            with self.assertRaisesRegex(ValueError, "source key"):
                a.source_map({bad: "a" * 64}, "", False)


if __name__ == "__main__":
    unittest.main()
