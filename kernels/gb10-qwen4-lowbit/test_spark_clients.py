"""Test admission resets, individual pauses, matched streams and display units."""

import unittest
from xml.etree import ElementTree as ET

import spark_clients as chart


def samples():
    rows = []
    for i in range(128):
        position = i % 32
        t = (1 + position // 8) * 500_000_000
        later = [2_300_000_000 + j * 50_000_000 for j in range(15)]
        rows.append({"chunks": [t, *later], "elapsed": 4_000_000_000})
    return rows


class Clients(unittest.TestCase):
    def test_pooled(self):
        report = chart.metrics(samples())
        self.assertEqual(report["pooled"]["over_1s"], 64)
        self.assertEqual(report["pooled"]["first"], 1250)
        self.assertEqual(report["pooled"]["sixteenth"], 3000)
        self.assertEqual([s["first"] for s in report["slots"]], [500, 1000, 1500, 2000])
        self.assertEqual([s["pause"] for s in report["slots"]], [1800, 1300, 800, 300])

    def test_pause(self):
        rows = samples()
        for i, r in enumerate(rows):
            a, b = ((1, 10), (2, 3), (9, 11), (10, 12))[i // 32]
            r["chunks"][:2] = [a * 1_000_000, b * 1_000_000]
        for group in chart.metrics(rows)["slots"]:
            self.assertEqual(group["pause"], 2)
            self.assertNotEqual(group["pause"], group["second"] - group["first"])

    def test_malformed(self):
        for mutate in (
            lambda d: d.pop(),
            lambda d: d[-1]["chunks"].pop(),
            lambda d: d[0]["chunks"].__setitem__(1, 500_000_000),
            lambda d: d[0]["chunks"].__setitem__(0, True),
            lambda d: d[4].update(elapsed=1),
        ):
            rows = samples()
            mutate(rows)
            with self.assertRaises(ValueError):
                chart.metrics(rows)

    def test_delta(self):
        a, b = samples(), samples()
        for r in b[::2]:
            r["chunks"][0] -= 1_000_000
        out = chart.compare(a, b)
        self.assertEqual(
            out["first"], {"wins": 64, "ties": 64, "median_change_ms": -0.5}
        )
        self.assertEqual(out["pause"]["median_change_ms"], 0.5)
        self.assertEqual(out["second"]["ties"], 128)
        b[5]["chunks"].append(3_100_000_000)
        with self.assertRaises(ValueError):
            chart.compare(a, b)

    def test_svg(self):
        data = dict.fromkeys(chart.LABELS, chart.metrics(samples()))
        root = ET.fromstring(chart.chart(data))
        self.assertEqual(root.attrib["aria-labelledby"], "title desc")
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertEqual(list(root.itertext()).count("1.800"), len(chart.LABELS))


if __name__ == "__main__":
    unittest.main()
