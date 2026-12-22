"""Cross-check the local prefill population and the two NLL axes."""

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_gap as g


class Comparison(unittest.TestCase):
    def setUp(self):
        self.q = json.loads((g.c.OUT / "summary.json").read_text())
        self.d = g.s.frozen()

    def test_exact_pair(self):
        rows = g.series(self.q, self.d)
        self.assertEqual((len(rows), rows[0][3]), (19, [0, 0]))
        self.assertEqual(rows[4][0], "kindlingai-tessera-v080-bit350")
        self.assertEqual(min(rows[4:], key=lambda x: x[2])[0], "sparkqwen-strict-093")
        svg = g.svg(rows)
        chart = ET.fromstring(svg)
        self.assertEqual(len(chart.findall(".//{*}circle")), 38)
        self.assertNotIn("coolcrisys-llamacpp", svg)

    def test_bad_values(self):
        for key, value in [
            ("count", 20),
            ("shift", 1.0),
            ("mean_nll", 1.25),
            ("mean_kl", -1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                source = self.q["ring-mid"]["short"]
                backup = source[key]
                try:
                    source[key] = value
                    g.series(self.q, self.d)
                finally:
                    source[key] = backup

    def test_missing_long(self):
        row = next(
            row
            for row in self.d["runs"]
            if g.s.primary(row) and row["nll"]["short"] is not None
        )
        row["nll"]["long_32k"] = None
        with self.assertRaises(ValueError):
            g.series(self.q, self.d)

    def test_unrepresentable(self):
        rows = g.series(self.q, self.d)
        tag, u, _, ci = rows[-1]
        rows[-1] = tag, u, -1, ci
        with self.assertRaises(ValueError):
            g.svg(rows)


if __name__ == "__main__":
    unittest.main()
