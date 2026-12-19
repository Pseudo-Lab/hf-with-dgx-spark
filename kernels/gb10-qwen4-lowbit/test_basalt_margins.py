"""Check BF16 winner changes, pooled denominators and paired intervals."""

import unittest
import xml.etree.ElementTree as ET

import basalt_margins as m


def sample(*, scale=1, changed=True):
    data = dict(zip(m.BANDS, (8, 10, 15, 7), strict=True))
    data.update(
        {
            band + "_changed": v if changed else 0
            for band, v in zip(m.BANDS, (4, 5, 1, 0), strict=True)
        }
    )
    data.update(
        n=40, top1=30 if changed else 40, candidate_in_base_ties=33 if changed else 40
    )
    return {k: v * scale for k, v in data.items()}


class TestMargins(unittest.TestCase):
    def test_denominators(self):
        row = m.rates(sample())
        self.assertEqual(row["all"], 0.25)
        self.assertEqual(row["tie"], 0.5)
        self.assertEqual(row["narrow"], 0.5)
        self.assertEqual(row["small_of_changes"], 0.9)
        self.assertEqual(row["outside_best"], 0.175)
        self.assertEqual(row["wide"], 0)

    def test_shared_draws(self):
        panels = {k: [sample(), sample(scale=3, changed=False)] for k in m.LABELS}
        result = m.analyze(panels, 128)
        for row in result["models"].values():
            self.assertEqual(row["rates"]["all"], 1 / 16)
            self.assertEqual(row["interval"]["all"], [0, 0.25])
            self.assertEqual(row, result["models"]["channel4"])
        ET.fromstring(m.chart(result))

    def test_empty_bucket(self):
        row = sample(changed=False)
        row.update(n=32, tie=0, top1=32, candidate_in_base_ties=32)
        result = m.analyze({k: [row] for k in m.LABELS}, 8)
        stats = result["models"]["packed3"]
        self.assertIsNone(stats["interval"]["tie"])
        self.assertIsNone(stats["rates"]["small_of_changes"])
        ET.fromstring(m.chart(result))

    def test_misalignment(self):
        panels = {k: [sample()] for k in m.LABELS}
        panels["ring-mid"][0].update(tie=7, wide=8)
        with self.assertRaisesRegex(ValueError, "Reference"):
            m.analyze(panels, 2)

    def test_impossible_tie(self):
        with self.assertRaisesRegex(ValueError, "conditional"):
            m.rates(sample() | {"candidate_in_base_ties": 35})


if __name__ == "__main__":
    unittest.main()
