"""The profile calculator must preserve units and the two measured orders."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_plans as plans


def sample():
    row = {
        "index": 0,
        "arm": "wide",
        "mode": "bf16",
        "command": ["--spark-1024", "bf16"],
        "until_output_ns": 4 * 10**9,
        "peak": 100,
        "reserved": 110,
        "timings": [{"key": k, "total_ns": 10**9} for k in plans.wide.SAMPLES],
        "proof": {k: {"tokens": 32} for k in plans.wide.CASES},
    }
    row["verified"] = plans.ev.fingerprint(row)
    table = {
        "rows": [
            {
                "index": 0,
                "arm": "wide",
                "to_output_s": 4,
                "peak": 100,
                "reserved": 110,
                **{k + "_tps": 32 for k in plans.wide.CASES},
            }
        ]
    }
    return row, table


class Plans(unittest.TestCase):
    def test_process(self):
        row, table = sample()
        p = plans.entry(row, "bf16", 0, "jobs", table)
        self.assertEqual(p["warm"]["struct"], [10**9] * 2)
        self.assertEqual(p["first"], 4 * 10**9)
        self.assertEqual(p["reserved"], 110)
        for name, v in (
            ("index", 1),
            ("mode", "w3-shared"),
            ("peak", 110),
            ("reserved", 90),
            ("until_output_ns", 10**10),
            ("command", []),
        ):
            d = copy.deepcopy(row)
            d[name] = v
            del d["verified"]
            d["verified"] = plans.ev.fingerprint(d)
            with self.assertRaises(ValueError):
                plans.entry(d, "bf16", 0, "jobs", table)

    def test_series(self):
        row, table = sample()
        table["rows"][0]["prose_tps"] = 33
        with self.assertRaises(ValueError):
            plans.entry(row, "bf16", 0, "jobs", table)
        row, table = sample()
        row["timings"][3]["key"] = "struct"
        del row["verified"]
        row["verified"] = plans.ev.fingerprint(row)
        with self.assertRaises(ValueError):
            plans.entry(row, "bf16", 0, "jobs", table)

    def test_page(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.html"
            text = plans.MARK + "{}</script>"
            path.write_text(text)
            plans.update(path, {"a": 10}, True)
            plans.update(path, {"a": 10}, False)
            self.assertEqual(path.read_text(), plans.MARK + '{"a":10}</script>')
            with self.assertRaises(ValueError):
                plans.update(path, {"a": 11}, False)
            with self.assertRaises(ValueError):
                plans.update(path, {"a": "</script>"}, True)
            path.write_text(text * 2)
            with self.assertRaises(ValueError):
                plans.update(path, {}, True)


if __name__ == "__main__":
    unittest.main()
