"""Exercise pairing, strata and strict decision margins on public controls."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import trellis_effects as effect


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = effect.ev.read(effect.ev.OUT / "reference.json")["quality"]

    def test_identity(self):
        with patch.object(effect.paired, "REPEATS", 16):
            data = effect.compare(self.ref, deepcopy(self.ref))
        for r in data["answers"].values():
            self.assertEqual(r["interval_pp"], [0, 0])
            self.assertEqual(r["holm_p"], 1.0)
            self.assertEqual(r["different"], 0)
            self.assertEqual(r["unchanged_logits"], r["n"])

    def test_pairing(self):
        for panel, key, metric in (
            ("kmmlu", "row", "first"),
            ("kmmlu", "ids_sha256", "restricted"),
            ("checks", "task", "json"),
            ("checks", "correct", "json"),
        ):
            alt = deepcopy(self.ref)
            row = alt[panel][0]
            row[key] = not row[key] if key == "correct" else None
            with self.subTest(key=key), self.assertRaises(ValueError):
                effect.contrast(self.ref, alt, metric)

    def test_duplicate(self):
        for panel, metric in (("kmmlu", "first"), ("checks", "json")):
            alt = deepcopy(self.ref)
            alt[panel][0] = alt[panel][1]
            with self.assertRaises(ValueError):
                effect.contrast(alt, alt, metric)

    def test_chart(self):
        import xml.etree.ElementTree as xml

        with patch.object(effect.paired, "REPEATS", 16):
            comparison = effect.compare(self.ref, deepcopy(self.ref))
        report = {
            "combined": {
                "base_ns": 4_000_000_000,
                "rust_ns": 2_000_000_000,
                "speedup": 2,
            },
            "pairs": {
                "channel-3/trellis-fit3": comparison,
                "reference/trellis-fit3": deepcopy(comparison),
            },
        }
        svg = effect.trellis_chart.render(report)
        root = xml.fromstring(svg)
        self.assertEqual(root.get("role"), "img")
        self.assertIn("2.00배", svg)
        comparison["answers"]["first"]["correct"] -= 1
        with self.assertRaises(ValueError):
            effect.trellis_chart.render(report)

    def test_tie(self):
        a = {"choice": "A", "scores": [1, 1, 1, -2]}
        b = {"choice": "C", "scores": [0, 0, 1, -2]}
        self.assertEqual(effect.margins.decision(a, b), (0, False, True))
        c = {"choice": "C", "scores": [3, 3, 4, 1]}
        self.assertEqual(effect.margins.decision(b, c), (2, True, False))


if __name__ == "__main__":
    unittest.main()
