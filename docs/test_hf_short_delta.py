"""Check 73 workloads, including one- and two-chunk CUDA Rust prefill."""

import unittest
from copy import deepcopy

from check_hf_short_delta import CASES, spec
from test_hf_scan import eager, record


class TestRecords(unittest.TestCase):
    def test_short(self):
        s = spec()
        rows = record(s)
        self.assertEqual(len(s.stable(eager(s))), 73)
        self.assertEqual(len(s.normalize(rows)), 73)
        ids = [i for i, x in enumerate(rows) if x["benchmark"] == s.focus]
        self.assertEqual(len(ids), len(CASES))
        for i in ids:
            x = rows[i]
            name = x["workload"]
            p = x["params"]
            self.assertEqual(p["rows"], 8 if name.endswith("8") else 16)
            self.assertEqual(p["width"], 64 if name.startswith("one") else 128)
            self.assertEqual(p["output_words"], p["rows"] * 524288 + p["tokens"] * 4096)
            for key in p:
                wrong = deepcopy(rows)
                wrong[i]["params"][key] = None
                with self.assertRaises(ValueError):
                    s.normalize(wrong)
            wrong = deepcopy(rows)
            wrong[i]["timing_mode"] = "eager"
            with self.assertRaises(ValueError):
                s.normalize(wrong)


if __name__ == "__main__":
    unittest.main()
