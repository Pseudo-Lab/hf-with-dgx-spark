"""Protect all QSA cutoffs, input fingerprints and graph modes."""

import unittest
from copy import deepcopy

from check_hf_group_qsa import CASES, spec
from test_hf_scan import eager, record


class TestRecords(unittest.TestCase):
    def test_qsa(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 69)
        self.assertEqual(len(s.normalize(rows)), 69)
        ids = [i for i, x in enumerate(rows) if x["benchmark"] == s.focus]
        self.assertEqual(len(ids), len(CASES))
        for i in ids:
            x = rows[i]
            p = x["params"]
            self.assertEqual(p["slots"], 32)
            self.assertEqual(p["rows"], 8 if x["workload"].endswith("_parts") else 32)
            self.assertIs(p["rust"], x["workload"].endswith("_rust"))
        for key in rows[ids[-1]]["params"]:
            wrong = deepcopy(rows)
            p = wrong[ids[-1]]["params"]
            p[key] = int(p[key]) if key == "rust" else 0
            with self.assertRaises(ValueError):
                s.normalize(wrong)
        with self.assertRaises(ValueError):
            s.normalize(rows[: ids[0]] + rows[ids[0] + 1 :])
        wrong = deepcopy(rows)
        wrong[ids[1]]["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            s.normalize(wrong)


if __name__ == "__main__":
    unittest.main()
