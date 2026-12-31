"""Reject malformed third-party timings, accidental pooling and stale presentation."""

import copy
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_panel as p
import spark_receipts as s


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = s.frozen()
        cls.focus = p.main_rows(cls.d)

    def test_levels(self):
        self.assertEqual(len(self.focus), 16)
        self.assertEqual(p.label(self.focus[0]), "theapathy-flux-v133")
        self.assertEqual(
            max(x["concurrency"]["8"]["rate"] for x in self.focus), 472.372
        )
        self.assertEqual(
            len([x for x in self.d["runs"] if x["source"] == "rounds"]), 71
        )

    def test_invalid(self):
        for k, v in (
            ("wall", [1, 1, 1]),
            ("rates", [100, 100]),
            ("input_tokens", [160] * 23),
            ("ttft", float("nan")),
        ):
            with self.subTest(k=k):
                bad = copy.deepcopy(self.d)
                p.main_rows(bad)[0]["concurrency"]["8"][k] = v
                with self.assertRaises(ValueError):
                    s.validate(bad)

    def test_no_double_count(self):
        bad = copy.deepcopy(self.d)
        inactive = next(r for r in bad["runs"] if not r["selected"])
        inactive["selected"] = True
        with self.assertRaises(ValueError):
            s.validate(bad)

    def test_cohort(self):
        for change in (
            {"comparison": "n/a"},
            {"selected": False},
            {"tp": 2},
            {"source": "summary"},
        ):
            self.assertFalse(s.primary({**self.focus[0], **change}))
        r = copy.deepcopy(self.focus[0])
        r["decode"]["code"]["passed"] -= 1
        self.assertFalse(s.primary(r))

    def test_no_script_injection(self):
        bad = copy.deepcopy(self.d)
        bad["runs"][0]["vendor"] = "</script><script>bad()</script>"
        self.assertNotIn("<script>bad()", p.html(bad))
        self.assertEqual(len(ET.fromstring(p.svg(self.d)).findall(".//{*}circle")), 34)

    def test_short_decode(self):
        trial = {
            "output_tokens": [256] * 5,
            "gate": {"passed": 5, "total": 5},
            "tokens_s": 160.257,
        }
        site = {
            "output_tokens": 256,
            "gate_passed": 5,
            "gate_total": 5,
            "tokens_s": 160.26,
        }
        self.assertEqual(s.workload(trial, site)["passed"], 5)
        trial["output_tokens"][0] = 8193
        with self.assertRaises(ValueError):
            s.workload(trial, site)
