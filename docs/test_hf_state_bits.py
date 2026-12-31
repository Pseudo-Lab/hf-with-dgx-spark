"""Keep the vector layout, full release and partial tail visible in the records."""

import unittest
from copy import deepcopy

from check_hf_state_bits import CASES, spec
from test_hf_scan import eager, record


class Capture(unittest.TestCase):
    def test_update(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 54)
        self.assertEqual(len(s.normalize(rows)), 54)
        ids = [
            i
            for i, r in enumerate(rows)
            if r["benchmark"] == s.focus and r["workload"] in CASES
        ]
        self.assertEqual(len(ids), 7)
        for i in ids:
            p = rows[i]["params"]
            self.assertEqual(p["output_words"], 4096 * p["slots"] * p["steps"])
            if rows[i]["workload"].endswith("_bits"):
                self.assertIs(p["pack_exponents"], True)
                for changed in (1, False, None):
                    wrong = deepcopy(rows)
                    wrong[i]["params"]["pack_exponents"] = changed
                    with self.assertRaises(ValueError):
                        s.normalize(wrong)
            for k in ("vector", "state_words", "period", "steps", "input_sha256"):
                wrong = deepcopy(rows)
                wrong[i]["params"][k] = int(p[k]) if k == "vector" else 0
                with self.assertRaises(ValueError):
                    s.normalize(wrong)
        with self.assertRaises(ValueError):
            s.normalize(rows[: ids[0]] + rows[ids[0] + 1 :])
        bad = deepcopy(rows)
        bad[ids[0]]["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            s.normalize(bad)


if __name__ == "__main__":
    unittest.main()
