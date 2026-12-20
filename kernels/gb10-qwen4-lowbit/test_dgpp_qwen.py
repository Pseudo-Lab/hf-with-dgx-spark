"""Regression tests for independent throughput and transcript checks."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import dgpp_qwen as dg


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = dg.ev.read(dg.OUTPUT)["records"]

    def test_rates(self):
        self.assertEqual(dg.rates("75.8–108.6"), [75.8, 108.6])
        self.assertEqual(dg.rates("197-279"), [197.0, 279.0])
        for bad in ("77–70", "2–inf", "nan–40", "0–1", "2-3-4"):
            with self.assertRaises(ValueError):
                dg.rates(bad)

    def test_deployment(self):
        v = dg.audit(self.source)
        self.assertFalse(v["overview_matches_rounded_c8"])
        self.assertAlmostEqual(v["class_mean"], 89.52)
        self.assertLess(v["class_harmonic"], v["class_mean"])
        self.assertEqual(v["prompt_lengths"], [75, 72, 79, 75, 73, 77, 69, 76])
        for k in (
            "concurrency",
            "cold_seconds",
            "decode",
            "modes",
            "grades",
            "prompts",
        ):
            x = deepcopy(self.source)
            x[k] = x[k][::-1]
            with (
                self.subTest(key=k),
                self.assertRaisesRegex(ValueError, "Different DGPP"),
            ):
                dg.audit(x)

    def test_failures(self):
        for k in ("modes", "wall", "grades", "prompts"):
            d = deepcopy(self.source)
            if k == "prompts":
                d[k][1] = d[k][0]
            elif k == "modes":
                d[k][2] = d[k][1]
            else:
                d[k][0] = [222, 164]
            with self.subTest(key=k), self.assertRaises(ValueError):
                dg.summary(d)

    def test_verify_before_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "serve_load.py").write_text("invalid syntax!")
            with self.assertRaisesRegex(ValueError, "Unexpected peer file"):
                dg.prompts(p)


if __name__ == "__main__":
    unittest.main()
