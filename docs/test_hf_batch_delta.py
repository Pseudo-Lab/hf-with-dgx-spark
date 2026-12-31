"""Reject an omitted capture, changed inputs or an incomplete observation."""

import unittest
from copy import deepcopy

from check_hf_batch_delta import spec
from test_hf_scan import eager, record


class Capture(unittest.TestCase):
    def test_update(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 41)
        self.assertEqual(len(s.normalize(rows)), 41)
        indices = [i for i, r in enumerate(rows) if r["benchmark"] == "Qwen4BatchDelta"]
        self.assertEqual(len(indices), 5)
        pairs = set()
        for idx in indices:
            p = rows[idx]["params"]
            pairs.add((p["slots"], p["period"]))
            self.assertEqual(p["state_words"], 524288 * p["slots"])
            self.assertEqual(p["output_words"], 16384 * p["slots"])
            for key in (
                "state_words",
                "output_words",
                "period",
                "warps",
                "steps",
                "input_sha256",
            ):
                changed = deepcopy(rows)
                changed[idx]["params"][key] = 0
                with self.assertRaises(ValueError):
                    s.normalize(changed)
            changed = deepcopy(rows)
            changed[idx]["timing_mode"] = "eager"
            with self.assertRaises(ValueError):
                s.normalize(changed)
            with self.assertRaises(ValueError):
                s.normalize(rows[:idx] + rows[idx + 1 :])
        self.assertEqual(pairs, {(2, 1), (2, 4), (8, 1), (8, 2), (8, 4)})


if __name__ == "__main__":
    unittest.main()
