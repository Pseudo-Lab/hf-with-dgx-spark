"""Negative tests for the two-carrier proof and paired grade calculation."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import lane_quality_check as v


class Quality(unittest.TestCase):
    def test_identity(self):
        key = "7" * 64
        meta = {k: {"verified": key} for k in v.CONTROLS}
        table = {"canonical": key, "stores": {"packed3": {"sha256": key}}}
        pilot = {"verified": key, "matrices": [table]}
        d = {
            "controls": dict.fromkeys(v.CONTROLS, key),
            "trial": key,
            "matrices": [deepcopy(table)],
        }
        v.identities(d, pilot, meta)
        for change in (
            {"trial": "a" * 64},
            {"controls": {}},
            {"matrices": []},
            {"matrices": [{**table, "canonical": "b" * 64}]},
        ):
            self.assertRaises(ValueError, v.identities, {**d, **change}, pilot, meta)
        d["matrices"][0]["stores"]["packed3"]["sha256"] = "1" * 64
        self.assertRaises(ValueError, v.identities, d, pilot, meta)

    def test_exact_pairs(self):
        rows = [{"id": i, "cache": i} for i in v.INDICES]
        anchor = {
            "passes": [
                {"answers": [rows[j] for j in v.lane.INDICES], "traces": {"short": 1}}
            ]
        }
        for b in (2, 3):
            d = {
                "passes": [
                    {
                        "mode": k,
                        "calls": v.lane.calls(k),
                        "traces": {"short": 1},
                        "validation_ns": 45,
                        "bytes": v.lane.size(k),
                        "answers": deepcopy(rows),
                    }
                    for k in v.lane.modes(b)[::-1]
                ]
            }
            self.assertEqual(v.runs(d, anchor, b), rows)
            for key, value in (
                ("traces", {}),
                ("answers", rows[:-1]),
                ("validation_ns", True),
                ("mode", f"packed{b}"),
                ("bytes", 8),
                ("calls", []),
            ):
                bad = deepcopy(d)
                bad["passes"][1][key] = value
                self.assertRaises(ValueError, v.runs, bad, anchor, b)
            d["passes"][1]["answers"][0]["cache"] = 4
            self.assertRaises(ValueError, v.runs, d, anchor, b)
            d["passes"][0]["answers"][0]["cache"] = 4
            self.assertRaises(ValueError, v.runs, d, anchor, b)

    def test_translation_blocks(self):
        left = []
        for key, size in v.holdout.COUNTS.items():
            left.extend(
                {
                    "task": "kmmlu",
                    "subject": key,
                    "row": j,
                    "correct": True,
                    "letter": "A",
                    "option_logits": [2, 1, 1, 1],
                    "first": True,
                    "choice": True,
                }
                for j in range(size)
            )
        for key in ("en", "ko"):
            left.extend(
                {
                    "task": key,
                    "row": j,
                    "correct": key == "ko",
                    "tagged": True,
                    "last_number": key == "ko",
                }
                for j in range(100)
            )
        for i, item in enumerate(left):
            item.update(
                length=3,
                ids_sha256=f"{i:064x}",
                output_sha256=f"{i + 450:064x}",
                eos=True,
            )
        right = deepcopy(left)
        for i, item in enumerate(right[250:]):
            item.update(
                correct=not item["correct"],
                last_number=not item["last_number"],
                output_sha256=f"{i + 900:064x}",
            )
        with patch.object(v.paired, "REPEATS", 31):
            before = {k: {"results": left} for k in v.CONTROLS}
            for result in v.contrasts(before, right).values():
                self.assertEqual(result["same_output"], 250)
                self.assertEqual(result["lost"], 100)
                self.assertEqual(result["gained"], 100)
                self.assertEqual(result["interval_pp"], [0, 0])


if __name__ == "__main__":
    unittest.main()
