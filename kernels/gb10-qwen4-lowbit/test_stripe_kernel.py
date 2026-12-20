"""Check identity, source and timing-order guards for the stripe decoder."""

import tempfile
import unittest
from pathlib import Path

import stripe_export
import stripe_kernel_check as ck


class Projections(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(stripe_export.sizes(0), (256 << 20, 2048))
        self.assertEqual(stripe_export.sizes(79), (128 << 20, 4096))
        for v in (80, -1, True):
            with self.assertRaises(ValueError):
                stripe_export.sizes(v)

    def test_bad_file(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "00.words").write_bytes(b"0")
            with self.assertRaises(ValueError):
                stripe_export.verify(
                    d,
                    0,
                    {"scales": "0" * 64, "candidates": {"stripe": {"words": "a" * 64}}},
                )

    def test_order(self):
        sample = {
            "output": {"plain": "a" * 64, "unit": "a" * 64, "stripe": "c" * 64},
            "us": [[1.0, 2.0, 3.0, 5.0, 4.0, 3.0]] * ck.TRIALS,
        }
        e = ck.times(sample)
        self.assertEqual(e, {"plain": 2.0, "unit": 3.0, "stripe": 4.0})
        self.assertEqual(ck.totals([e, e])["stripe_speed"], 0.5)
        for bad in (
            dict(sample, output=dict(sample["output"], unit="b" * 64)),
            dict(sample, us=sample["us"][:-1]),
            dict(sample, us=[[1.0, 2.0, 3.0, 4.0, 5.0, float("inf")]] * ck.TRIALS),
        ):
            with self.assertRaises(ValueError):
                ck.times(bad)

    def test_row(self):
        src = {
            "input": "a" * 64,
            "scales": "b" * 64,
            "candidates": {"stripe": {"words": "c" * 64}},
        }
        record = {
            "matrix": 0,
            "source": src["input"],
            "scales": src["scales"],
            "words": "c" * 64,
            "packed": "3" * 64,
            "bf16": "d" * 64,
            "table": "f" * 64,
        }
        lanes = 256 * 2048 * 1024 // 32
        record["bytes"] = 8 * lanes + 16 * ((lanes + 4) // 5) + 4096
        self.assertEqual(ck.row(record, src, 0), record["bytes"])
        for bad in (
            dict(record, bytes=record["bytes"] - 2048),
            dict(record, words="d" * 64),
            dict(record, table="bad"),
        ):
            with self.assertRaises(ValueError):
                ck.row(bad, src, 0)


if __name__ == "__main__":
    unittest.main()
