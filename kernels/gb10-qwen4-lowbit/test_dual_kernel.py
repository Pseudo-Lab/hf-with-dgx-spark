"""The half split changes neither packet lengths nor the tied control."""

import unittest

import dual_kernel_check as ck
import stripe_kernel_check as base


class Split(unittest.TestCase):
    def test_layout(self):
        fit = {"sign": ck.dual.WALSH, "bank": [240] * 42, "winner": "walsh-half"}
        ck.layout(fit)
        for field, value in (
            ("sign", [0] * 42),
            ("bank", [240] * 41 + [170]),
            ("winner", "search-half"),
        ):
            with self.assertRaises(ValueError):
                ck.layout(dict(fit, **{field: value}))

    def test_paired(self):
        d = {
            "output": {"stripe": "a" * 64, "tied": "a" * 64, "dual": "b" * 64},
            "us": [[5.0, 3.0, 2.0, 4.0, 5.0, 7.0]] * base.TRIALS,
        }
        x = base.times(d, ck.PROFILE)
        self.assertEqual(x, {"stripe": 6.0, "tied": 4.0, "dual": 3.0})
        self.assertEqual(base.totals([x], ck.PROFILE)["dual_speed"], 2.0)
        for edge in ("tied", "stripe"):
            with self.assertRaises(ValueError):
                base.times(
                    dict(d, output=dict(d["output"], **{edge: "d" * 64})), ck.PROFILE
                )
        with self.assertRaises(ValueError):
            base.times(d)

    def test_storage(self):
        for i, (m, k) in enumerate(base.GEO):
            n = 256 * m * k // 32
            size = 8 * n + 16 * ((n + 4) // 5) + 256 * m // 128 + 42 * 16
            record = {
                "matrix": i,
                "source": "a" * 64,
                "scales": "b" * 64,
                "words": "c" * 64,
                "packed": "d" * 64,
                "bf16": "e" * 64,
                "table": "f" * 64,
                "bytes": size,
            }
            expected = {
                "input": "a" * 64,
                "scales": "b" * 64,
                "candidates": {"dual": {"words": "c" * 64}},
            }
            self.assertEqual(base.row(record, expected, i, ck.PROFILE), size)
            for x in (size - 1, size + 2048 - 672, size + 1):
                with self.assertRaises(ValueError):
                    base.row(dict(record, bytes=x), expected, i, ck.PROFILE)
            self.assertEqual(
                base.row(
                    dict(record, bytes=size + 1376),
                    dict(expected, candidates={"stripe": {"words": "c" * 64}}),
                    i,
                ),
                size + 1376,
            )


if __name__ == "__main__":
    unittest.main()
