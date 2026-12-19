"""Exercise completion-time and length checks without a model."""

import unittest
import xml.etree.ElementTree as ET

import basalt_times as b


class TestSpeedup(unittest.TestCase):
    def setUp(self):
        self.proof = {k: {"tokens": 200, "eos": True} for k in b.LABELS}
        self.values = {
            "ms": {"median": 1000, "all": [1100, 1000, 900]},
            "wall_tps": {"median": 200, "all": [2000 / 11, 200, 2000 / 9]},
        }
        ref = {
            "ms": {"median": 5000, "all": [5000]},
            "wall_tps": {"median": 40, "all": [40]},
        }
        self.report = {
            "timing": {
                "reference": dict.fromkeys(b.LABELS, ref),
                "periodic128": dict.fromkeys(b.LABELS, self.values),
            }
        }

    def test_figure(self):
        rows = b.rows(self.report, self.proof, "reference")
        self.assertEqual(rows[0], ("conv", 200, True, 5, 1))
        svg = ET.fromstring(b.chart((rows, rows)))
        labels = list(svg.itertext())
        self.assertEqual(labels.count("5.00×"), 6)
        self.assertEqual(labels.count("200.00"), 6)
        self.assertEqual(labels.count("EOS"), 6)

    def test_unsaved_tokens(self):
        self.proof["prose"]["eos"] = False
        with self.assertRaisesRegex(ValueError, "length"):
            b.rows(self.report, self.proof, "reference")

    def test_first_token_included(self):
        self.values["wall_tps"]["all"][1] = 199
        self.values["wall_tps"]["median"] = 199
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            b.duration(self.values, 200, 3)

    def test_single_trial(self):
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            b.duration(self.values, 200, 1)

    def test_stale_medians(self):
        self.values["ms"]["median"] = 900
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            b.duration(self.values, 200, 3)


if __name__ == "__main__":
    unittest.main()
