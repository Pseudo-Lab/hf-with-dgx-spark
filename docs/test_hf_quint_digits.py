"""Do not accept a changed decoder, launch size or input stream."""

import json
import unittest

import check_hf_quint_digits as audit


class TestTokens(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(audit.REPORT.read_text())
        self.rows = {r["workload"]: r for r in self.data["rows"]["bits-a"]["lowbit"]}

    def test_rates(self):
        audit.verify(self.data, False)
        values = audit.comparisons(self.data)
        self.assertEqual(set(values), {"1", "32"})
        for n in (1, 32):
            row = values[str(n)]
            self.assertEqual(len(row["us"]), 4)
            for i, j in ((0, 1), (1, 2), (1, 3), (2, 3)):
                case = row["paired"][f"{i}_to_{j}"]
                self.assertEqual(len(case["paired"]), 4)
                self.assertEqual(case["wins"], sum(x > 1 for x in case["paired"]))
                self.assertAlmostEqual(case["speed"], row["us"][i] / row["us"][j])
                a, b = (
                    self.rows[audit.name(n, audit.VARIANTS[k])]["device_samples_ms"]
                    for k in (i, j)
                )
                self.assertAlmostEqual(
                    case["paired"][audit.cli.RUNS.index("bits-a")], sum(a) / sum(b)
                )

    def test_fields(self):
        row = self.rows["quint84_n32_s8_mul"]
        original = row["params"]
        for k, value in {
            "profile": "dual84",
            "token_policy": "token",
            "warps": [8, 8],
            "n": 1,
            "jobs": 8,
            "stride": 0,
            "group": True,
            "bank_bytes": 4096,
            "projection_bytes": 256,
            "scale_bytes": 2048,
            "banks_sha256": "1" * 64,
            "source_sha256": "2" * 64,
            "inputs_sha256": "3" * 64,
            "scales_sha256": "4" * 64,
            "reference_sha256": audit.INPUTS["1"]["reference_sha256"],
        }.items():
            row["params"] = original | {k: value}
            with self.subTest(field=k), self.assertRaises(ValueError):
                audit.verify(self.data, False)
        row["params"] = original
        row["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            audit.verify(self.data, False)


if __name__ == "__main__":
    unittest.main()
